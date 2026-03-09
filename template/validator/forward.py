"""
Production-grade validator forward pass.

Integrates with production-ready scoring and reward modules.
"""

import uuid
import tempfile
import requests
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

try:
    import bittensor as bt
    import numpy as np
except ImportError:
    logging.warning("bittensor not available")

from dotenv import load_dotenv
from template.protocol import AgentSubmission
from template.utils.uids import get_random_uids
from template.validator.reward import get_rewards as compute_rewards
from template.validator.config_production import (
    ValidatorConfig,
    CHALLENGE_API,
    GROUND_TRUTH_API,
    VALIDATION_API,
    get_validator_headers,
    resolve_agent_api_key,
)

load_dotenv()


def _get_logger():
    try:
        return bt.logging
    except Exception:
        return logging


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def api_post(url: str, payload: Dict[str, Any]) -> Optional[Dict]:
    """Fire-and-forget API POST — never raises."""
    logger = _get_logger()
    try:
        r = requests.post(url, json=payload, headers=get_validator_headers(), timeout=15)
        if not r.ok:
            logger.warning(f"API {url} → {r.status_code}")
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.warning(f"API POST failed {url}: {e}")
        return None


def normalize_rewards(rewards: "np.ndarray") -> "np.ndarray":
    """
    Normalize reward array to [0, 1].

    Always returns a 1-d float32 array regardless of input shape.
    If all scores are identical we return raw values clipped to [0, 1].
    """
    try:
        rewards = np.atleast_1d(
            np.nan_to_num(np.asarray(rewards, dtype=np.float32), nan=0.0)
        )
        if rewards.size == 0:
            return rewards
        rmin, rmax = float(np.min(rewards)), float(np.max(rewards))
        if rmax == rmin:
            return np.clip(rewards, 0.0, 1.0).astype(np.float32)
        normalized = (rewards - rmin) / (rmax - rmin)
        return np.clip(normalized, 0.0, 1.0).astype(np.float32)
    except Exception as e:
        _get_logger().error(f"Normalization failed: {e}")
        n = len(rewards) if hasattr(rewards, "__len__") else 1
        return np.zeros(n, dtype=np.float32)


def _report_error(
    session_id: str,
    stage: str,
    exc: Exception,
    validator_address: str,
) -> None:
    """Post error + complete to validation API."""
    _get_logger().error(f"Stage '{stage}' failed: {exc}")
    api_post(f"{VALIDATION_API}/{session_id}/error", {
        "stage":            stage,
        "message":          str(exc),
        "timestamp":        iso_now(),
        "validatorAddress": validator_address,
    })
    api_post(f"{VALIDATION_API}/{session_id}/complete", {
        "validatorAddress": validator_address,
        "metrics": {
            "totalQueryTime": 0, "averageRewardScore": 0,
            "successRate": 0,    "failureCount": 0, "validFindings": 0,
        },
    })


def _safe_address(validator_self) -> str:
    try:
        return validator_self.wallet.hotkey.ss58_address
    except Exception:
        return "unknown"


async def forward(validator_self) -> List[Optional[AgentSubmission]]:
    """
    Main validator forward pass.

    1.  Sample active miners
    2.  Start session on validation backend
    3.  Fetch challenge from audit API
    4.  Fetch ground truth
    5.  Query miners via dendrite
    6.  Score responses via reward module
    7.  Log per-miner results to validation backend
    8.  Normalize + update chain weights
    9.  Complete session
    """
    logger            = _get_logger()
    session_id        = None
    session_confirmed = False
    temp_dir          = None

    try:
        config            = ValidatorConfig.production()
        validator_address = _safe_address(validator_self)

        # ── 1. Sample active miners ──────────────────────────────────────
        miner_uids = get_random_uids(
            validator_self, k=validator_self.config.neuron.sample_size
        )
        if hasattr(miner_uids, "tolist"):
            miner_uids = miner_uids.tolist()
        miner_uids = [
            uid for uid in miner_uids
            if validator_self.metagraph.axons[uid].is_serving
        ]

        if not miner_uids:
            logger.warning("No serving miners after filter — skipping round")
            return []

        # ── 2. Start session ─────────────────────────────────────────────
        start_resp = api_post(f"{VALIDATION_API}/start", {
            "sampledMinerCount": len(miner_uids),
            "sampledMinerUids":  miner_uids,
            "validatorAddress":  validator_address,
            "configVersion":     config.config_version,
        })

        if not start_resp or not start_resp.get("sessionId"):
            logger.error("Session start failed — aborting round")
            return []

        session_id        = start_resp["sessionId"]
        session_confirmed = True
        logger.info(f"Session started: {session_id}")

        # ── 3. Fetch challenge ───────────────────────────────────────────
        try:
            challenge_resp = requests.get(CHALLENGE_API, timeout=10)
            challenge_resp.raise_for_status()
            challenge  = challenge_resp.json()
            project_id = challenge.get("project_id")
            if not project_id:
                raise ValueError("Missing project_id in challenge response")
        except Exception as e:
            _report_error(session_id, "challenge-fetch", e, validator_address)
            return []

        api_post(f"{VALIDATION_API}/{session_id}/challenge", {
            "projectId":        project_id,
            "description":      challenge.get("description"),
            "difficulty":       challenge.get("difficulty"),
            "createdAt":        iso_now(),
            "rawData":          challenge,
            "validatorAddress": validator_address,
        })
        logger.info(f"Challenge fetched: {project_id}")

        # ── 4. Fetch ground truth ────────────────────────────────────────
        try:
            gt_resp = requests.get(
                f"{GROUND_TRUTH_API}/{project_id}", timeout=10
            )
            gt_resp.raise_for_status()
            ground_truth = gt_resp.json()
            if not ground_truth:
                raise ValueError(f"Empty ground truth for {project_id}")
        except Exception as e:
            _report_error(session_id, "ground-truth-fetch", e, validator_address)
            return []

        # ── 5. Query miners ──────────────────────────────────────────────
        axons = [validator_self.metagraph.axons[uid] for uid in miner_uids]
        responses = await validator_self.dendrite(
            axons=axons,
            synapse=AgentSubmission(
                prompt="Send GitHub repo URL containing agent.py"
            ),
            deserialize=True,
            timeout=config.dendrite_timeout,
        )

        # ── 6. Score ─────────────────────────────────────────────────────
        temp_dir = Path(tempfile.mkdtemp(prefix="validator_"))
        (
            reward_array,
            total_tokens_in,
            total_tokens_out,
            total_cost_usd,
            total_findings,
            total_critical,
        ) = compute_rewards(
            responses=responses,
            challenge=challenge,
            ground_truth=ground_truth,
            temp_dir=temp_dir,
            miner_uids=miner_uids,
            strict_mode=False,
            api_key=resolve_agent_api_key(),
        )

        logger.info(
            f"Round cost: tokens_in={total_tokens_in} "
            f"tokens_out={total_tokens_out} cost=${total_cost_usd:.6f} | "
            f"findings={total_findings} critical={total_critical}"
        )

        # ── 7. Log per-miner results ─────────────────────────────────────
        success_count = 0
        for i, (response, score) in enumerate(zip(responses, reward_array)):
            uid        = miner_uids[i]
            score_f    = float(score)
            is_success = score_f > 0.0
            if is_success:
                success_count += 1

            api_post(f"{VALIDATION_API}/{session_id}/miner-response", {
                "minerUid":         uid,
                "githubUrl":        getattr(response, "github_url", None),
                "success":          is_success,
                "timestamp":        iso_now(),
                "validatorAddress": validator_address,
                "rewardScore":      score_f,
            })
            api_post(f"{VALIDATION_API}/{session_id}/miner-reward", {
                "minerUid":         uid,
                "rewardScore":      score_f,
                "rewardReason":     "Success" if is_success else "Failed",
                "validatorAddress": validator_address,
            })

        # ── 8. Normalize + update chain ──────────────────────────────────
        normalized = normalize_rewards(reward_array)
        if normalized.size > 0:
            validator_self.update_scores(normalized.tolist(), miner_uids)
        else:
            logger.warning("Empty reward array — skipping update_scores")

        api_post(f"{VALIDATION_API}/{session_id}/rewards-update", {
            "minerUids":        miner_uids,
            "rewards":          normalized.tolist() if normalized.size > 0 else [],
            "validatorAddress": validator_address,
        })

        logger.info(
            f"Rewards: {success_count}/{len(miner_uids)} success | "
            f"mean={float(normalized.mean()):.4f}" if normalized.size > 0
            else f"Rewards: {success_count}/{len(miner_uids)} success | empty array"
        )

        # ── 9. Complete session ──────────────────────────────────────────
        api_post(f"{VALIDATION_API}/{session_id}/complete", {
            "validatorAddress": validator_address,
            "metrics": {
                "totalQueryTime":     0,
                "averageRewardScore": round(float(normalized.mean()), 6)
                                      if normalized.size > 0 else 0,
                "successRate":        round(
                    (success_count / len(miner_uids)) * 100, 2
                ),
                "failureCount":  len(miner_uids) - success_count,
                "validFindings": total_findings,
            },
        })
        logger.info(f"Session complete: {session_id} | findings={total_findings}")

        return responses

    except Exception as e:
        logger.error(f"Critical error in forward: {e}")
        if session_confirmed and session_id:
            _report_error(session_id, "validator-critical", e, _safe_address(validator_self))
        return []

    finally:
        if temp_dir and temp_dir.exists():
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)