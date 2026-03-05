import os
from dataclasses import dataclass

from template.validator.config_common import LogLevel


@dataclass
class ScoringConfig:
    """Configuration for scoring module."""

    # Scoring weights (must sum to 1.0)
    f1_weight: float = 0.70
    severity_weight: float = 0.20
    metadata_weight: float = 0.10

    # Metadata evaluation: files_analyzed ratio tolerance
    files_analyzed_ratio_min: float = 0.5
    files_analyzed_ratio_max: float = 2.0

    # Logging
    log_level: LogLevel = LogLevel.INFO
    detailed_metrics: bool = False  # Log individual metric components

    def __post_init__(self):
        """Validate configuration after initialization."""
        total_weight = self.f1_weight + self.severity_weight + self.metadata_weight
        if abs(total_weight - 1.0) > 0.001:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total_weight}")

        if self.files_analyzed_ratio_min >= self.files_analyzed_ratio_max:
            raise ValueError(
                f"Min ratio ({self.files_analyzed_ratio_min}) must be < "
                f"max ratio ({self.files_analyzed_ratio_max})"
            )

    @classmethod
    def from_env(cls) -> "ScoringConfig":
        """Create config from environment variables."""
        return cls(
            f1_weight=float(os.getenv("SCORING_F1_WEIGHT", "0.70")),
            severity_weight=float(os.getenv("SCORING_SEVERITY_WEIGHT", "0.20")),
            metadata_weight=float(os.getenv("SCORING_METADATA_WEIGHT", "0.10")),
            files_analyzed_ratio_min=float(os.getenv("SCORING_FILES_RATIO_MIN", "0.5")),
            files_analyzed_ratio_max=float(os.getenv("SCORING_FILES_RATIO_MAX", "2.0")),
            log_level=LogLevel(os.getenv("SCORING_LOG_LEVEL", "INFO")),
            detailed_metrics=os.getenv("SCORING_DETAILED_METRICS", "").lower() == "true",
        )
