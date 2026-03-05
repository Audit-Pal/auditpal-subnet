import os
from dataclasses import dataclass, field

from template.validator.reward_config import RewardConfig
from template.validator.scoring_config import ScoringConfig


@dataclass
class ValidatorConfig:
    """Master configuration for validator."""

    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    # Global settings
    enable_monitoring: bool = True
    metrics_export_interval: int = 300  # seconds

    @classmethod
    def from_env(cls) -> "ValidatorConfig":
        """Create config from environment variables."""
        return cls(
            scoring=ScoringConfig.from_env(),
            reward=RewardConfig.from_env(),
            enable_monitoring=os.getenv("ENABLE_MONITORING", "true").lower() == "true",
            metrics_export_interval=int(os.getenv("METRICS_EXPORT_INTERVAL", "300")),
        )

    @classmethod
    def default(cls) -> "ValidatorConfig":
        """Get default configuration."""
        return cls()

    @classmethod
    def development(cls) -> "ValidatorConfig":
        """Get development configuration with verbose logging."""
        return cls(
            scoring=ScoringConfig(detailed_metrics=True),
            reward=RewardConfig(log_miner_details=True, strict_mode=False),
            enable_monitoring=True,
        )

    @classmethod
    def production(cls) -> "ValidatorConfig":
        """Get production configuration with safe defaults."""
        return cls(
            scoring=ScoringConfig(detailed_metrics=False),
            reward=RewardConfig(
                log_miner_details=False,
                strict_mode=False,  # Continue on errors
                preserve_failed_outputs=False,
            ),
            enable_monitoring=True,
            metrics_export_interval=60,
        )


# Re-export for compatibility with older imports.
__all__ = ["ValidatorConfig", "ScoringConfig", "RewardConfig"]
