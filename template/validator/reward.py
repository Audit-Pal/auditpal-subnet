"""
Production-grade reward computation for agent validation.

Handles miner response validation, agent execution, and reward calculation
with comprehensive error handling and logging.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

import numpy as np

try:
    import bittensor as bt
    BITTENSOR_AVAILABLE = True
except ImportError:
    BITTENSOR_AVAILABLE = False
    logging.warning("bittensor not available - using standard logging")

from template.protocol import AgentSubmission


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
    """Get bittensor logger if available, otherwise use standard logging."""
    if BITTENSOR_AVAILABLE:
        return bt.logging
    return logging


def _validate_response(response: Optional[AgentSubmission], miner_uid: int) -> str:
    """
    Validate miner response and extract GitHub URL.
    
    Args:
        response: Miner's response
        miner_uid: UID of the miner
        
    Returns:
        str: Validated GitHub URL
        
    Raises:
        RewardError: If response is invalid
    """
    logger = _get_logger()
    
    if response is None:
        raise RewardError("Response is None")
    
    if not hasattr(response, 'github_url'):
        raise RewardError("Response missing github_url attribute")
    
    if not response.github_url:
        raise RewardError("Empty github_url")
    
    repo_url = response.github_url.strip()
    
    # Validate GitHub URL format
    if not repo_url.startswith(("https://github.com/", "http://github.com/")):
        raise RewardError(f"Invalid GitHub URL format: {repo_url}")
    
    return repo_url


def _validate_challenge(challenge: Any) -> None:
    """
    Validate challenge data structure.
    
    Raises:
        RewardError: If challenge is invalid
    """
    if not challenge or not isinstance(challenge, dict):
        raise RewardError("Challenge must be a non-empty dictionary")


def _write_json_file(filepath: Path, data: Dict[str, Any], operation_name: str) -> None:
    """
    Write JSON data to file with error handling.
    
    Raises:
        RewardError: If file write fails
    """
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    except IOError as e:
        raise RewardError(f"Failed to {operation_name}: {e}")


def _validate_agent_output(agent_output: Any) -> None:
    """
    Validate that agent produced output.
    
    Raises:
        RewardError: If output is invalid
    """
    if agent_output is None:
        raise RewardError("Agent execution returned None")
    
    if not isinstance(agent_output, dict):
        raise RewardError(
            f"Agent output must be dictionary, got {type(agent_output).__name__}"
        )


def reward(
    response: Optional[AgentSubmission],
    challenge: Dict[str, Any],
    temp_dir: Path,
    miner_uid: int,
    agent_timeout: int = 60,
) -> Tuple[float, Optional[str]]:
    """
    Compute reward for a single miner response.
    
    This function:
    1. Validates the miner response (GitHub URL format)
    2. Validates the challenge data
    3. Writes input and output files
    4. Executes the agent
    5. Validates agent output
    
    Args:
        response: Miner's response containing github_url
        challenge: Challenge data to send to agent
        temp_dir: Temporary directory for file operations
        miner_uid: UID of the miner being evaluated
        agent_timeout: Timeout for agent execution in seconds
        
    Returns:
        Tuple of (reward_value, error_message)
        - reward_value: 1.0 if successful, 0.0 if failed
        - error_message: None if successful, error string if failed
    """
    logger = _get_logger()
    github_url = None
    
    try:
        # Validate response
        github_url = _validate_response(response, miner_uid)
        
        # Validate challenge
        _validate_challenge(challenge)
        
        # Ensure temp directory exists
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Create unique file paths
        input_file = temp_dir / f"input_miner_{miner_uid}.json"
        output_file = temp_dir / f"output_miner_{miner_uid}.json"
        
        # Write input file
        _write_json_file(input_file, challenge, "write input file")
        
        # Import agent runner (late import to handle missing dependencies)
        try:
            from template.validator.agent_runner import wrun_github_agent
        except ImportError as e:
            raise RewardError(f"Failed to import agent_runner: {e}")
        
        logger.info(f"Miner {miner_uid}: Running agent from {github_url}")
        
        # Execute agent
        agent_output = wrun_github_agent(
            repo_url=github_url,
            task_file=str(input_file),
            output_file=str(output_file),
            agent_timeout=agent_timeout,
        )
        
        # Validate agent output
        _validate_agent_output(agent_output)
        
        # Write output file
        _write_json_file(output_file, agent_output, "write output file")
        
        logger.info(f"Miner {miner_uid}: Agent execution successful")
        return 1.0, None
    
    except RewardError as e:
        error_msg = str(e)
        logger.warning(f"Miner {miner_uid}: Reward error: {error_msg}")
        return 0.0, error_msg
    except Exception as e:
        error_msg = f"Unexpected error: {e}"
        logger.error(f"Miner {miner_uid}: {error_msg}", exc_info=True)
        return 0.0, error_msg


def get_rewards(
    responses: List[Optional[AgentSubmission]],
    challenge: Dict[str, Any],
    temp_dir: Path,
    miner_uids,
    agent_timeout: int = 100000,
    strict_mode: bool = False,
) -> np.ndarray:
    """
    Compute rewards for a batch of miner responses.
    
    Args:
        responses: List of miner responses
        challenge: Challenge data
        temp_dir: Temporary directory for file operations
        miner_uids: List of miner UIDs corresponding to responses
        agent_timeout: Timeout for agent execution in seconds
        strict_mode: If True, raise exception on validation errors; if False, log and continue
        
    Returns:
        np.ndarray: Array of rewards (1.0 for success, 0.0 for failure)
        
    Raises:
        ValueError: In strict mode if inputs are invalid
    """
    logger = _get_logger()
    
    try:
        # Normalize miner_uids to list
        if isinstance(miner_uids, np.ndarray):
            miner_uids = miner_uids.tolist()
        elif not isinstance(miner_uids, list):
            miner_uids = list(miner_uids)
        
        # Validate inputs
        if len(responses) == 0:
            error_msg = "Empty responses list"
            logger.warning(f"get_rewards: {error_msg}")
            if strict_mode:
                raise ValueError(error_msg)
            return np.array([], dtype=np.float32)
        
        if len(responses) != len(miner_uids):
            error_msg = (
                f"Responses length ({len(responses)}) != "
                f"miner_uids length ({len(miner_uids)})"
            )
            logger.error(f"get_rewards: {error_msg}")
            if strict_mode:
                raise ValueError(error_msg)
            # Return zeros for all if lengths don't match
            return np.zeros(len(responses), dtype=np.float32)
        
        # Initialize rewards array
        rewards = np.zeros(len(responses), dtype=np.float32)
        
        logger.info(
            f"Computing rewards for {len(responses)} miners, "
            f"timeout={agent_timeout}s, strict_mode={strict_mode}"
        )
        
        # Compute rewards
        for i, (response, miner_uid) in enumerate(zip(responses, miner_uids)):
            try:
                reward_value, error_msg = reward(
                    response=response,
                    challenge=challenge,
                    temp_dir=temp_dir,
                    miner_uid=miner_uid,
                    agent_timeout=agent_timeout,
                )
                rewards[i] = reward_value
                
                if error_msg:
                    logger.debug(f"Miner {miner_uid}: {error_msg}")
            
            except Exception as e:
                error_msg = f"Failed to compute reward: {e}"
                logger.error(f"Miner {miner_uid}: {error_msg}", exc_info=True)
                
                if strict_mode:
                    raise
                
                rewards[i] = 0.0
        
        # Log summary
        success_count = np.sum(rewards > 0)
        
        if len(rewards) > 0:
            logger.info(
                f"Rewards computed: {int(success_count)}/{len(responses)} successful, "
                f"mean={np.mean(rewards):.3f}, min={np.min(rewards):.3f}, "
                f"max={np.max(rewards):.3f}"
            )
        
        return rewards
    
    except Exception as e:
        logger.error(f"get_rewards failed: {e}", exc_info=True)
        if strict_mode:
            raise
        return np.zeros(len(responses) if responses else 0, dtype=np.float32)