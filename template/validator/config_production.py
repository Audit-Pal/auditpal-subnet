"""
Central configuration for the AuditPal validator.

All constants, API endpoints, env var names, and tunable parameters live here.
Import this module everywhere — never hardcode values in forward.py, reward.py,
or scoring.py directly.

Environment variables (set in .env or shell):
    AGENT_API_KEY         Generic LLM key (checked first)
    GEMINI_API_KEY        Gemini-specific fallback
    OPENAI_API_KEY        OpenAI-specific fallback
    ANTHROPIC_API_KEY     Anthropic-specific fallback
    VALIDATOR_API_KEY     Key for the validation backend
    CHALLENGE_API_URL     Override challenge endpoint
    GROUND_TRUTH_API_URL  Override ground truth endpoint
    VALIDATION_API_URL    Override validation backend endpoint
    DENDRITE_TIMEOUT      Dendrite query timeout in seconds
    CONFIG_VERSION        Config version string reported to backend
    SCORING_F1_WEIGHT     Override F1 weight (default 0.70)
    SCORING_SEV_WEIGHT    Override severity weight (default 0.20)
    SCORING_META_WEIGHT   Override metadata weight (default 0.10)
    ENABLE_MONITORING     Enable metrics monitoring (default true)
    METRICS_EXPORT_INTERVAL Metrics export interval in seconds (default 60)
"""

import os
from dataclasses import dataclass, field

from template.validator.reward import RewardConfig
from template.validator.scoring import ScoringConfig


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

CHALLENGE_API = os.getenv(
    "CHALLENGE_API_URL",
    "https://audit-api-two.vercel.app/api/challenges/random",
)
GROUND_TRUTH_API = os.getenv(
    "GROUND_TRUTH_API_URL",
    "https://audit-api-two.vercel.app/api/challenges/report",
)
VALIDATION_API = os.getenv(
    "VALIDATION_API_URL",
    "https://subnet-core-backend.vercel.app/api/validation",
)


# ---------------------------------------------------------------------------
# API key resolution
# ---------------------------------------------------------------------------

def resolve_agent_api_key() -> str:
    """
    Return the first non-empty LLM API key found in the environment.
    Supports any provider — whichever key is set will be used.
    """
    return (
        os.getenv("AGENT_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    )


def get_validator_headers() -> dict:
    """HTTP headers for validation backend requests. Called per-request so
    the key is always read after dotenv is loaded."""
    return {
        "x-api-key":    os.getenv("VALIDATOR_API_KEY", ""),
        "Content-Type": "application/json",
    }


# ---------------------------------------------------------------------------
# Master validator config
# ---------------------------------------------------------------------------

@dataclass
class ValidatorConfig:
    """Master configuration for the validator."""

    scoring:  ScoringConfig = field(default_factory=ScoringConfig)
    reward:   RewardConfig  = field(default_factory=RewardConfig)

    # Network
    dendrite_timeout: float = 12.0
    config_version:   str   = "v2.0.0"

    # Observability
    enable_monitoring:        bool = True
    metrics_export_interval:  int  = 60   # seconds

    @classmethod
    def from_env(cls) -> "ValidatorConfig":
        """Load every value from environment variables."""
        return cls(
            scoring=ScoringConfig.from_env(),
            reward=RewardConfig.from_env(),
            dendrite_timeout=float(os.getenv("DENDRITE_TIMEOUT", "12.0")),
            config_version=os.getenv("CONFIG_VERSION", "v2.0.0"),
            enable_monitoring=os.getenv("ENABLE_MONITORING", "true").lower() == "true",
            metrics_export_interval=int(
                os.getenv("METRICS_EXPORT_INTERVAL", "60")
            ),
        )

    @classmethod
    def default(cls) -> "ValidatorConfig":
        """Default configuration — same as bare construction."""
        return cls()

    @classmethod
    def development(cls) -> "ValidatorConfig":
        """Verbose logging, strict errors, detailed metrics."""
        return cls(
            scoring=ScoringConfig(detailed_metrics=True),
            reward=RewardConfig(log_miner_details=True, strict_mode=False),
            dendrite_timeout=12.0,
            enable_monitoring=True,
            metrics_export_interval=300,
        )

    @classmethod
    def production(cls) -> "ValidatorConfig":
        """Production-safe defaults — load overrides from env."""
        return cls.from_env()


# Re-export for compatibility with older imports.
__all__ = ["ValidatorConfig", "ScoringConfig", "RewardConfig",
           "CHALLENGE_API", "GROUND_TRUTH_API", "VALIDATION_API",
           "resolve_agent_api_key", "get_validator_headers"]