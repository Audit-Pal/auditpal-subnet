
import os
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class LogLevel(str, Enum):
    """Logging level enumeration."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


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
            raise ValueError(
                f"Scoring weights must sum to 1.0, got {total_weight}"
            )
        
        if self.files_analyzed_ratio_min >= self.files_analyzed_ratio_max:
            raise ValueError(
                f"Min ratio ({self.files_analyzed_ratio_min}) must be < "
                f"max ratio ({self.files_analyzed_ratio_max})"
            )
    
    @classmethod
    def from_env(cls) -> 'ScoringConfig':
        """Create config from environment variables."""
        return cls(
            f1_weight=float(os.getenv('SCORING_F1_WEIGHT', '0.70')),
            severity_weight=float(os.getenv('SCORING_SEVERITY_WEIGHT', '0.20')),
            metadata_weight=float(os.getenv('SCORING_METADATA_WEIGHT', '0.10')),
            files_analyzed_ratio_min=float(
                os.getenv('SCORING_FILES_RATIO_MIN', '0.5')
            ),
            files_analyzed_ratio_max=float(
                os.getenv('SCORING_FILES_RATIO_MAX', '2.0')
            ),
            log_level=LogLevel(os.getenv('SCORING_LOG_LEVEL', 'INFO')),
            detailed_metrics=os.getenv('SCORING_DETAILED_METRICS', '').lower() == 'true',
        )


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
    def from_env(cls) -> 'RewardConfig':
        """Create config from environment variables."""
        return cls(
            default_agent_timeout=int(
                os.getenv('REWARD_AGENT_TIMEOUT', '600')
            ),
            max_agent_retries=int(
                os.getenv('REWARD_MAX_RETRIES', '1')
            ),
            retry_backoff_seconds=int(
                os.getenv('REWARD_RETRY_BACKOFF', '5')
            ),
            temp_dir_cleanup=os.getenv('REWARD_TEMP_CLEANUP', 'true').lower() == 'true',
            preserve_failed_outputs=os.getenv('REWARD_PRESERVE_FAILED', '').lower() == 'true',
            log_level=LogLevel(os.getenv('REWARD_LOG_LEVEL', 'INFO')),
            log_miner_details=os.getenv('REWARD_LOG_DETAILS', 'true').lower() == 'true',
            strict_mode=os.getenv('REWARD_STRICT_MODE', '').lower() == 'true',
        )


@dataclass
class ValidatorConfig:
    """Master configuration for validator."""
    
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    
    # Global settings
    enable_monitoring: bool = True
    metrics_export_interval: int = 300  # seconds
    
    @classmethod
    def from_env(cls) -> 'ValidatorConfig':
        """Create config from environment variables."""
        return cls(
            scoring=ScoringConfig.from_env(),
            reward=RewardConfig.from_env(),
            enable_monitoring=os.getenv('ENABLE_MONITORING', 'true').lower() == 'true',
            metrics_export_interval=int(
                os.getenv('METRICS_EXPORT_INTERVAL', '300')
            ),
        )
    
    @classmethod
    def default(cls) -> 'ValidatorConfig':
        """Get default configuration."""
        return cls()
    
    @classmethod
    def development(cls) -> 'ValidatorConfig':
        """Get development configuration with verbose logging."""
        return cls(
            scoring=ScoringConfig(
                log_level=LogLevel.DEBUG,
                detailed_metrics=True,
            ),
            reward=RewardConfig(
                log_level=LogLevel.DEBUG,
                log_miner_details=True,
                strict_mode=False,
            ),
            enable_monitoring=True,
        )
    
    @classmethod
    def production(cls) -> 'ValidatorConfig':
        """Get production configuration with safe defaults."""
        return cls(
            scoring=ScoringConfig(
                log_level=LogLevel.INFO,
                detailed_metrics=False,
            ),
            reward=RewardConfig(
                log_level=LogLevel.WARNING,
                log_miner_details=False,
                strict_mode=False,  # Continue on errors
                preserve_failed_outputs=False,
            ),
            enable_monitoring=True,
            metrics_export_interval=60,  # More frequent exports
        )


# ============================================================================
# QUICK REFERENCE
# ============================================================================

"""
QUICK START GUIDE
=================

1. BASIC USAGE (Development)
    config = ValidatorConfig.development()
    
2. PRODUCTION SETUP
    config = ValidatorConfig.production()
    
3. CUSTOM CONFIGURATION
    config = ValidatorConfig(
        scoring=ScoringConfig(
            f1_weight=0.70,
            severity_weight=0.20,
            metadata_weight=0.10,
        ),
        reward=RewardConfig(
            default_agent_timeout=120,
            strict_mode=False,
        ),
    )
    
4. FROM ENVIRONMENT
    config = ValidatorConfig.from_env()
    
ENVIRONMENT VARIABLES
=====================

Scoring:
    SCORING_F1_WEIGHT               Default: 0.70
    SCORING_SEVERITY_WEIGHT         Default: 0.20
    SCORING_METADATA_WEIGHT         Default: 0.10
    SCORING_FILES_RATIO_MIN         Default: 0.5
    SCORING_FILES_RATIO_MAX         Default: 2.0
    SCORING_LOG_LEVEL              Default: INFO
    SCORING_DETAILED_METRICS        Default: false

Reward:
    REWARD_AGENT_TIMEOUT            Default: 60
    REWARD_MAX_RETRIES              Default: 1
    REWARD_RETRY_BACKOFF            Default: 5
    REWARD_TEMP_CLEANUP             Default: true
    REWARD_PRESERVE_FAILED          Default: false
    REWARD_LOG_LEVEL               Default: INFO
    REWARD_LOG_DETAILS             Default: true
    REWARD_STRICT_MODE             Default: false

Global:
    ENABLE_MONITORING               Default: true
    METRICS_EXPORT_INTERVAL         Default: 300

USAGE IN CODE
=============

# In your validator.py or similar:

from config_production import ValidatorConfig

# Load configuration
if os.getenv('ENVIRONMENT') == 'production':
    config = ValidatorConfig.production()
else:
    config = ValidatorConfig.development()

# Use in scoring
from score_production import score_with_ground_truth

score = score_with_ground_truth(
    agent_output=agent_output,
    ground_truth=ground_truth,
)

# Use in reward computation
from reward_production import get_rewards

rewards = get_rewards(
    responses=responses,
    challenge=challenge,
    temp_dir=temp_dir,
    miner_uids=miner_uids,
    agent_timeout=config.reward.default_agent_timeout,
    strict_mode=config.reward.strict_mode,
)

VALIDATION CHECKS
=================

The configuration validates:
✓ Scoring weights sum to 1.0
✓ Ratio bounds are sensible
✓ Timeout values are positive
✓ All required fields are present
✓ Log levels are valid

Example:
    # This will raise ValueError
    bad_config = ScoringConfig(
        f1_weight=0.50,
        severity_weight=0.30,
        metadata_weight=0.30,  # Total = 1.10, invalid!
    )

MONITORING & ALERTING
=====================

Key metrics to monitor:
    - Mean reward score (target: >0.9)
    - Mean findings F1 score (target: >0.8)
    - Success rate (target: >95%)
    - Agent timeout rate (target: <1%)
    - Miner uptime by UID

Set alerts for:
    - Mean score < 0.7 (quality degradation)
    - Success rate < 90% (infrastructure issues)
    - Severe mismatch in file counts (data corruption)
    - Repeated timeouts from same miner (performance issue)

BACKWARDS COMPATIBILITY
=======================

When upgrading:
    1. Test with development config first
    2. Use feature flags for new scoring weights
    3. Gradual rollout: canary → staging → production
    4. Keep previous config version as fallback

Gradual weight change example:
    if miner_uid in canary_miners:
        config = ScoringConfig(
            f1_weight=0.75,      # Increased from 0.70
            severity_weight=0.15, # Decreased from 0.20
            metadata_weight=0.10,
        )
    else:
        config = ScoringConfig()  # Use defaults

"""


if __name__ == "__main__":
    # Example usage and validation
    
    print("Development Config:")
    dev_config = ValidatorConfig.development()
    print(f"  Scoring weights: F1={dev_config.scoring.f1_weight}, "
          f"Severity={dev_config.scoring.severity_weight}, "
          f"Metadata={dev_config.scoring.metadata_weight}")
    print(f"  Agent timeout: {dev_config.reward.default_agent_timeout}s")
    print()
    
    print("Production Config:")
    prod_config = ValidatorConfig.production()
    print(f"  Scoring weights: F1={prod_config.scoring.f1_weight}, "
          f"Severity={prod_config.scoring.severity_weight}, "
          f"Metadata={prod_config.scoring.metadata_weight}")
    print(f"  Agent timeout: {prod_config.reward.default_agent_timeout}s")
    print(f"  Strict mode: {prod_config.reward.strict_mode}")
    print()
    
    print("✓ All configurations validated successfully")