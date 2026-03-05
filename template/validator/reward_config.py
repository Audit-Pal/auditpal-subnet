import os
from dataclasses import dataclass

from template.validator.config_common import LogLevel


@dataclass
class RewardConfig:
    """Configuration for reward computation."""

    # Agent execution
    default_agent_timeout: int = 60  # seconds
    max_agent_retries: int = 1
    retry_backoff_seconds: int = 5

    # File operations
    temp_dir_cleanup: bool = True
    preserve_failed_outputs: bool = False  # Keep files from failed runs

    # Logging
    log_level: LogLevel = LogLevel.INFO
    log_miner_details: bool = True

    # Validation
    strict_mode: bool = False  # Fail on any validation error
    require_matching_file_counts: bool = False

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.default_agent_timeout <= 0:
            raise ValueError("Agent timeout must be positive")
        if self.max_agent_retries < 0:
            raise ValueError("Max retries cannot be negative")

    @classmethod
    def from_env(cls) -> "RewardConfig":
        """Create config from environment variables."""
        return cls(
            default_agent_timeout=int(os.getenv("REWARD_AGENT_TIMEOUT", "600")),
            max_agent_retries=int(os.getenv("REWARD_MAX_RETRIES", "1")),
            retry_backoff_seconds=int(os.getenv("REWARD_RETRY_BACKOFF", "5")),
            temp_dir_cleanup=os.getenv("REWARD_TEMP_CLEANUP", "true").lower() == "true",
            preserve_failed_outputs=os.getenv("REWARD_PRESERVE_FAILED", "").lower() == "true",
            log_level=LogLevel(os.getenv("REWARD_LOG_LEVEL", "INFO")),
            log_miner_details=os.getenv("REWARD_LOG_DETAILS", "true").lower() == "true",
            strict_mode=os.getenv("REWARD_STRICT_MODE", "").lower() == "true",
        )
