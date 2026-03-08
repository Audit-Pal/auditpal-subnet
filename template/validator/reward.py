"""
Production-grade reward computation for agent validation.

Handles miner response validation, agent execution, and reward calculation
with comprehensive error handling and logging.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

import numpy as np
from template.validator.config_common import LogLevel

try:
    import bittensor as bt
    BITTENSOR_AVAILABLE = True
except ImportError:
    BITTENSOR_AVAILABLE = False
    logging.warning("bittensor not available - using standard logging")

from template.protocol import AgentSubmission
from template.validator.scoring import score_with_ground_truth, ScoringError


@dataclass
class RewardConfig:
    """Configuration for reward computation."""

    max_agent_retries: int = 1
    retry_backoff_seconds: int = 5
    temp_dir_cleanup: bool = True
    preserve_failed_outputs: bool = False
    log_level: LogLevel = LogLevel.INFO
    log_miner_details: bool = True
    strict_mode: bool = False
    require_matching_file_counts: bool = False

    def __post_init__(self):
        if self.max_agent_retries < 0:
            raise ValueError("Max retries cannot be negative")

    @classmethod
    def from_env(cls) -> "RewardConfig":
        return cls(
            max_agent_retries=int(os.getenv("REWARD_MAX_RETRIES", "1")),
            retry_backoff_seconds=int(os.getenv("REWARD_RETRY_BACKOFF", "5")),
            temp_dir_cleanup=os.getenv("REWARD_TEMP_CLEANUP", "true").lower() == "true",
            preserve_failed_outputs=os.getenv("REWARD_PRESERVE_FAILED", "").lower() == "true",
            log_level=LogLevel(os.getenv("REWARD_LOG_LEVEL", "INFO")),
            log_miner_details=os.getenv("REWARD_LOG_DETAILS", "true").lower() == "true",
            strict_mode=os.getenv("REWARD_STRICT_MODE", "").lower() == "true",
        )


@dataclass
class RewardResult:
    """Container for reward computation results."""
    miner_uid: int
    reward_value: float
    success: bool
    error_message: Optional[str] = None
    github_url: Optional[str] = None


class RewardError(Exception):
    """Raised when reward computation encounters an error."""
    pass


def _get_logger():
    return bt.logging if BITTENSOR_AVAILABLE else logging


def _validate_response(response: Optional[AgentSubmission], miner_uid: int) -> str:
    if response is None:
        raise RewardError("Response is None")
    if not hasattr(response, 'github_url'):
        raise RewardError("Response missing github_url attribute")
    if not response.github_url:
        raise RewardError("Empty github_url")

    repo_url = response.github_url.strip()
    if not repo_url.startswith(("https://github.com/", "http://github.com/")):
        raise RewardError(f"Invalid GitHub URL format: {repo_url}")
    return repo_url


def _validate_challenge(challenge: Any) -> None:
    if not challenge or not isinstance(challenge, dict):
        raise RewardError("Challenge must be a non-empty dictionary")


def _validate_ground_truth(ground_truth: Any) -> None:
    if not ground_truth or not isinstance(ground_truth, dict):
        raise RewardError("Ground truth must be a non-empty dictionary")


def _write_json_file(filepath: Path, data: Dict[str, Any], operation_name: str) -> None:
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(__import__('json').dumps(data, indent=2))
    except IOError as e:
        raise RewardError(f"Failed to {operation_name}: {e}")


def _validate_agent_output(agent_output: Any) -> None:
    if agent_output is None:
        raise RewardError("Agent execution returned None")
    if not isinstance(agent_output, dict):
        raise RewardError(
            f"Agent output must be dictionary, got {type(agent_output).__name__}"
        )


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    """
    Resolve API key from explicit param or environment variable fallback chain.
    Supports any LLM provider — whichever env var is set will be used.
    """
    return (
        api_key
        or os.getenv("AGENT_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    )


def reward(
    response: Optional[AgentSubmission],
    challenge: Dict[str, Any],
    ground_truth: Dict[str, Any],
    temp_dir: Path,
    miner_uid: int,
    api_key: Optional[str] = None,
) -> Tuple[float, Optional[str]]:
    """
    Compute reward for a single miner response.

    Scoring breakdown:
      70%  F1 (precision + recall of findings)
      20%  Severity correctness on matched findings
      10%  Metadata schema quality

    Returns:
        Tuple of (score, error_message). score is in [0.0, 1.0].
    """
    logger = _get_logger()

    try:
        github_url = _validate_response(response, miner_uid)
        _validate_challenge(challenge)
        _validate_ground_truth(ground_truth)

        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        input_file  = temp_dir / f"input_miner_{miner_uid}.json"
        output_file = temp_dir / f"output_miner_{miner_uid}.json"

        _write_json_file(input_file, challenge, "write input file")

        try:
            from template.validator.agent_runner import run_github_agent
        except ImportError as e:
            raise RewardError(f"Failed to import agent_runner: {e}")

        logger.info(f"Miner {miner_uid}: Running agent from {github_url}")

        agent_output = run_github_agent(
            repo_url=github_url,
            task_file=str(input_file),
            output_file=str(output_file),
            api_key=_resolve_api_key(api_key),
        )

        _validate_agent_output(agent_output)
        _write_json_file(output_file, agent_output, "write output file")

        score = float(score_with_ground_truth(
            agent_output=agent_output,
            ground_truth=ground_truth,
        ))
        score = max(0.0, min(1.0, score))

        logger.info(f"Miner {miner_uid}: Score={score:.4f} (url={github_url})")
        return score, None

    except (RewardError, ScoringError) as e:
        error_msg = str(e)
        logger.warning(f"Miner {miner_uid}: Reward error: {error_msg}")
        return 0.0, error_msg
    except Exception as e:
        error_msg = f"Unexpected error: {e}"
        logger.error(f"Miner {miner_uid}: {error_msg}")
        return 0.0, error_msg


def get_rewards(
    responses: List[Optional[AgentSubmission]],
    challenge: Dict[str, Any],
    ground_truth: Dict[str, Any],
    temp_dir: Path,
    miner_uids,
    strict_mode: bool = False,
    api_key: Optional[str] = None,
) -> np.ndarray:
    """
    Compute rewards for a batch of miner responses.

    Returns:
        np.ndarray: Array of quality scores in [0.0, 1.0]
    """
    logger = _get_logger()

    try:
        if isinstance(miner_uids, np.ndarray):
            miner_uids = miner_uids.tolist()
        elif not isinstance(miner_uids, list):
            miner_uids = list(miner_uids)

        if len(responses) == 0:
            logger.warning("get_rewards: Empty responses list")
            if strict_mode:
                raise ValueError("Empty responses list")
            return np.array([], dtype=np.float32)

        if len(responses) != len(miner_uids):
            error_msg = (
                f"Responses length ({len(responses)}) != "
                f"miner_uids length ({len(miner_uids)})"
            )
            logger.error(f"get_rewards: {error_msg}")
            if strict_mode:
                raise ValueError(error_msg)
            return np.zeros(len(responses), dtype=np.float32)

        rewards = np.zeros(len(responses), dtype=np.float32)

        logger.info(
            f"Computing rewards for {len(responses)} miners, strict_mode={strict_mode}"
        )

        for i, (response, miner_uid) in enumerate(zip(responses, miner_uids)):
            try:
                reward_value, error_msg = reward(
                    response=response,
                    challenge=challenge,
                    ground_truth=ground_truth,
                    temp_dir=temp_dir,
                    miner_uid=miner_uid,
                    api_key=api_key,
                )
                rewards[i] = reward_value
                if error_msg:
                    logger.debug(f"Miner {miner_uid}: {error_msg}")

            except Exception as e:
                logger.error(f"Miner {miner_uid}: Failed to compute reward: {e}")
                if strict_mode:
                    raise
                rewards[i] = 0.0

        if len(rewards) > 0:
            logger.info(
                f"Rewards computed: {int(np.sum(rewards > 0))}/{len(responses)} successful, "
                f"mean={np.mean(rewards):.3f}, min={np.min(rewards):.3f}, "
                f"max={np.max(rewards):.3f}"
            )

        return rewards

    except Exception as e:
        logger.error(f"get_rewards failed: {e}")
        if strict_mode:
            raise
        return np.zeros(len(responses) if responses else 0, dtype=np.float32)