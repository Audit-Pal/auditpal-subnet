"""
Production-grade validator forward pass.

Integrates with production-ready scoring and reward modules.
"""

import os
import uuid
import time
import tempfile
import requests
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any

try:
    import bittensor as bt
    import numpy as np
except ImportError:
    logging.warning("bittensor not available")

from dotenv import load_dotenv
from template.protocol import AgentSubmission
from template.utils.uids import get_random_uids

# Production modules
from template.validator.scoring import score_with_ground_truth, ScoringError
from template.validator.reward import get_rewards as compute_rewards
from template.validator.config_production import ValidatorConfig

load_dotenv()

# Constants
CHALLENGE_API = "https://audit-api-two.vercel.app/api/challenges/random"
GROUND_TRUTH_API = "https://audit-api-two.vercel.app/api/challenges/report"
VALIDATION_API = "https://subnet-core-backend.vercel.app/api/validation"

_HEADERS = {
    "x-api-key": os.environ.get("GEMINI_API_KEY", ""),
    "Content-Type": "application/json",
}


def _get_logger():
    """Get logger - use bittensor if available."""
    try:
        return bt.logging
    except:
        return logging


def iso_now() -> str:
    """ISO timestamp."""
    return datetime.utcnow().isoformat()


def api_post(url: str, payload: Dict[str, Any]) -> Optional[Dict]:
    """Fire-and-forget API POST - never raises."""
    logger = _get_logger()
    try:
        r = requests.post(url, json=payload, headers=_HEADERS, timeout=15)
        if not r.ok:
            logger.warning(f"API {url} → {r.status_code}")
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.warning(f"API POST failed {url}: {e}")
        return None


def normalize_rewards(rewards: np.ndarray) -> np.ndarray:
    """Normalize reward array to [0,1]."""
    try:
        rewards = np.nan_to_num(rewards, nan=0.0)
        if np.all(rewards == 0) or np.max(rewards) == np.min(rewards):
            return np.full_like(rewards, 0.5, dtype=np.float32)
        normalized = (rewards - np.min(rewards)) / (np.max(rewards) - np.min(rewards))
        return np.clip(normalized, 0.0, 1.0).astype(np.float32)
    except Exception as e:
        _get_logger().error(f"Normalization failed: {e}")
        return np.zeros_like(rewards, dtype=np.float32)


async def forward(validator_self) -> List[Optional[AgentSubmission]]:
    """
    Main validator forward pass - production ready.
    
    1. Sample miners
    2. Start session
    3. Fetch challenge + ground truth
    4. Query miners
    5. Score via production reward module
    6. Log results
    7. Update chain
    """
    logger = _get_logger()
    session_id = str(uuid.uuid4())
    temp_dir = None
    
    try:
        config = ValidatorConfig.production()
        
        # 1. Sample active miners
        miner_uids = get_random_uids(validator_self, k=validator_self.config.neuron.sample_size)
        if hasattr(miner_uids, "tolist"):
            miner_uids = miner_uids.tolist()
        miner_uids = [uid for uid in miner_uids if validator_self.metagraph.axons[uid].is_serving]
        
        if not miner_uids:
            logger.warning("No active miners - skipping round")
            return []
        
        validator_address = validator_self.wallet.hotkey.ss58_address
        
        # 2. Start session
        start_resp = api_post(f"{VALIDATION_API}/start", {
            "sampledMinerCount": len(miner_uids),
            "sampledMinerUids": miner_uids,
            "validatorAddress": validator_address,
            "configVersion": "v2.0.0",
        })
        
        if not start_resp or not start_resp.get("sessionId"):
            logger.error("Session start failed")
            return []
        
        session_id = start_resp["sessionId"]
        logger.info(f"✓ Session: {session_id}")
        
        # 3. Fetch challenge
        try:
            challenge_resp = requests.get(CHALLENGE_API, timeout=10)
            challenge_resp.raise_for_status()
            challenge = challenge_resp.json()
            project_id = challenge.get("project_id")
            
            if not project_id:
                raise ValueError("Missing project_id")
        except Exception as e:
            api_post(f"{VALIDATION_API}/{session_id}/error", {
                "stage": "challenge-fetch",
                "message": str(e),
                "timestamp": iso_now(),
                "validatorAddress": validator_address,
            })
            api_post(f"{VALIDATION_API}/{session_id}/complete", {
                "validatorAddress": validator_address,
                "metrics": {"totalQueryTime": 0, "averageRewardScore": 0, "successRate": 0, "failureCount": 0, "validFindings": 0},
            })
            return []
        
        api_post(f"{VALIDATION_API}/{session_id}/challenge", {
            "projectId": project_id,
            "description": challenge.get("description"),
            "difficulty": challenge.get("difficulty"),
            "createdAt": iso_now(),
            "rawData": challenge,
            "validatorAddress": validator_address,
        })
        logger.info(f"✓ Challenge: {project_id}")
        
        # 4. Fetch ground truth
        try:
            gt_resp = requests.get(f"{GROUND_TRUTH_API}/{project_id}", timeout=10)
            gt_resp.raise_for_status()
            ground_truth = gt_resp.json()
            if not ground_truth:
                raise ValueError(f"Empty ground truth for {project_id}")
        except Exception as e:
            api_post(f"{VALIDATION_API}/{session_id}/error", {
                "stage": "ground-truth-fetch",
                "message": str(e),
                "timestamp": iso_now(),
                "validatorAddress": validator_address,
            })
            api_post(f"{VALIDATION_API}/{session_id}/complete", {
                "validatorAddress": validator_address,
                "metrics": {"totalQueryTime": 0, "averageRewardScore": 0, "successRate": 0, "failureCount": 0, "validFindings": 0},
            })
            return []
        
        # 5. Query miners
        axons = [validator_self.metagraph.axons[uid] for uid in miner_uids]
        responses = await validator_self.dendrite(
            axons=axons,
            synapse=AgentSubmission(prompt="Send GitHub repo URL containing agent.py"),
            deserialize=True,
            timeout=12.0,
        )
        
        # 6. Score via production reward module
        temp_dir = Path(tempfile.mkdtemp(prefix="validator_"))
        reward_array = compute_rewards(
            responses=responses,
            challenge=challenge,
            temp_dir=temp_dir,
            miner_uids=miner_uids,
            strict_mode=False,
        )
        
        # 7. Log each miner
        success_count = 0
        for i, (response, score) in enumerate(zip(responses, reward_array)):
            uid = miner_uids[i]
            score_f = float(score)
            is_success = score_f > 0.0
            
            if is_success:
                success_count += 1
            
            api_post(f"{VALIDATION_API}/{session_id}/miner-response", {
                "minerUid": uid,
                "githubUrl": getattr(response, "github_url", None),
                "success": is_success,
                "timestamp": iso_now(),
                "validatorAddress": validator_address,
                "rewardScore": score_f,
            })
            
            api_post(f"{VALIDATION_API}/{session_id}/miner-reward", {
                "minerUid": uid,
                "rewardScore": score_f,
                "rewardReason": "Success" if is_success else "Failed",
                "validatorAddress": validator_address,
            })
        
        # 8. Normalize + update chain
        normalized = normalize_rewards(reward_array)
        validator_self.update_scores(normalized.tolist(), miner_uids)
        
        api_post(f"{VALIDATION_API}/{session_id}/rewards-update", {
            "minerUids": miner_uids,
            "rewards": normalized.tolist(),
            "validatorAddress": validator_address,
        })
        
        logger.info(f"✓ Rewards: {success_count}/{len(miner_uids)} success | mean={float(normalized.mean()):.4f}")
        
        # 9. Complete session
        api_post(f"{VALIDATION_API}/{session_id}/complete", {
            "validatorAddress": validator_address,
            "metrics": {
                "totalQueryTime": 0,
                "averageRewardScore": round(float(normalized.mean()), 6),
                "successRate": round((success_count / len(miner_uids)) * 100, 2),
                "failureCount": len(miner_uids) - success_count,
                "validFindings": 0,
            }
        })
        logger.info(f"✓ Session complete: {session_id}")
        
        return responses
    
    except Exception as e:
        logger.error(f"✗ Critical error: {e}", exc_info=True)
        
        api_post(f"{VALIDATION_API}/{session_id}/error", {
            "stage": "validator-critical",
            "message": str(e),
            "timestamp": iso_now(),
            "validatorAddress": getattr(getattr(validator_self, "wallet", None), "hotkey", type("", (), {"ss58_address": "unknown"})()).ss58_address,
        })
        
        return []
    
    finally:
        if temp_dir and temp_dir.exists():
            try:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            except:
                pass