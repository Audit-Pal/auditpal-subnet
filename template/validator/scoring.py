"""
Production-grade scoring module for evaluating agent findings against ground truth.

Matching strategy
-----------------
Findings are matched by **location proximity**, not by ID or title string equality.
The original ID-based match was broken in practice because:
  - Agent IDs are sha256(file+line+title) and never equal ground-truth IDs
  - Title strings from an LLM rarely match ground-truth titles exactly

The fuzzy matcher works as follows:
  1. Normalise file paths to basename so absolute agent paths match relative GT paths.
  2. For each ground-truth finding, find the best unmatched agent finding that:
       a. Reports the same file (basename match), AND
       b. Reports a line number within LINE_WINDOW lines of the GT line.
  3. If GT has no line number, fall back to vulnerability_type match within the file.
  4. Each agent finding can only be claimed once (greedy, closest-first).
  5. TP = matched pairs, FP = unmatched agent findings, FN = unmatched GT findings.

Scoring weights:
  70% F1 score  |  20% severity accuracy  |  10% metadata quality
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass

try:
    import bittensor as bt
    BITTENSOR_AVAILABLE = True
except ImportError:
    BITTENSOR_AVAILABLE = False
    logging.warning("bittensor not available - using standard logging")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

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

    detailed_metrics: bool = False

    def __post_init__(self):
        total = self.f1_weight + self.severity_weight + self.metadata_weight
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total}")
        if self.files_analyzed_ratio_min >= self.files_analyzed_ratio_max:
            raise ValueError(
                f"Min ratio ({self.files_analyzed_ratio_min}) must be < "
                f"max ratio ({self.files_analyzed_ratio_max})"
            )

    @classmethod
    def from_env(cls) -> "ScoringConfig":
        return cls(
            f1_weight=float(os.getenv("SCORING_F1_WEIGHT", "0.70")),
            severity_weight=float(os.getenv("SCORING_SEVERITY_WEIGHT", "0.20")),
            metadata_weight=float(os.getenv("SCORING_METADATA_WEIGHT", "0.10")),
            files_analyzed_ratio_min=float(os.getenv("SCORING_FILES_RATIO_MIN", "0.5")),
            files_analyzed_ratio_max=float(os.getenv("SCORING_FILES_RATIO_MAX", "2.0")),
            detailed_metrics=os.getenv("SCORING_DETAILED_METRICS", "").lower() == "true",
        )


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ScoringMetrics:
    """Container for scoring metrics and components."""
    f1_score: float
    precision: float
    recall: float
    severity_score: float
    metadata_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    severity_matches: int
    final_score: float


class ScoringError(Exception):
    """Raised when scoring encounters invalid input."""
    pass


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Maximum line distance to consider a location match.
LINE_WINDOW = 5


def _get_logger():
    return bt.logging if BITTENSOR_AVAILABLE else logging


def _validate_dict(obj: Any, field_name: str) -> None:
    if not isinstance(obj, dict):
        raise ScoringError(f"{field_name} must be a dictionary, got {type(obj).__name__}")


def _validate_list(obj: Any, field_name: str) -> None:
    if not isinstance(obj, list):
        raise ScoringError(f"{field_name} must be a list, got {type(obj).__name__}")


def _basename(path_str: Optional[str]) -> str:
    """Return the final component of a path string, lower-cased."""
    if not path_str:
        return ""
    return Path(path_str).name.lower()


def _line(finding: Dict[str, Any]) -> Optional[int]:
    """Return the line number from a finding, or None if absent/zero."""
    raw = finding.get("line_number") or finding.get("line")
    try:
        val = int(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def _vuln_type(finding: Dict[str, Any]) -> str:
    """Normalised vulnerability type string."""
    raw = finding.get("vulnerability_type") or finding.get("kind") or ""
    return raw.lower().strip()


# ---------------------------------------------------------------------------
# Fuzzy location-based matcher
# ---------------------------------------------------------------------------

def _match_findings(
    gt_findings: List[Dict[str, Any]],
    agent_findings: List[Dict[str, Any]],
    line_window: int = LINE_WINDOW,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Match ground-truth findings to agent findings by file + line proximity.

    Returns a list of (gt_finding, agent_finding) matched pairs.
    Each agent finding appears in at most one pair (greedy, closest-first).
    """
    agent_by_file: Dict[str, List[Tuple[Optional[int], str, Dict[str, Any]]]] = {}
    for af in agent_findings:
        key = _basename(af.get("file") or af.get("location", ""))
        agent_by_file.setdefault(key, []).append(
            (_line(af), _vuln_type(af), af)
        )

    matched_agent: Set[int] = set()
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    agent_index = {id(af): i for i, af in enumerate(agent_findings)}

    for gf in gt_findings:
        file_key = _basename(gf.get("file") or gf.get("location", ""))
        gt_line  = _line(gf)
        gt_vtype = _vuln_type(gf)

        candidates = agent_by_file.get(file_key, [])
        best: Optional[Tuple[int, Dict[str, Any]]] = None

        for (agent_line, agent_vtype, af) in candidates:
            idx = agent_index[id(af)]
            if idx in matched_agent:
                continue

            if gt_line is not None and agent_line is not None:
                dist = abs(gt_line - agent_line)
                if dist <= line_window:
                    score = dist * 2 - (1 if gt_vtype and gt_vtype == agent_vtype else 0)
                    if best is None or score < best[0]:
                        best = (score, af)
            elif gt_line is None and gt_vtype and gt_vtype == agent_vtype:
                if best is None:
                    best = (0, af)

        if best is not None:
            _, matched_af = best
            matched_agent.add(agent_index[id(matched_af)])
            pairs.append((gf, matched_af))

    return pairs


# ---------------------------------------------------------------------------
# Metric calculators
# ---------------------------------------------------------------------------

def _calculate_f1_metrics(
    n_gt: int,
    n_agent: int,
    n_matched: int,
) -> Tuple[float, float, float, int, int, int]:
    """Return (f1, precision, recall, tp, fp, fn)."""
    tp = n_matched
    fp = n_agent - n_matched
    fn = n_gt - n_matched

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )
    return f1, precision, recall, tp, fp, fn


def _calculate_severity_score(
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Tuple[float, int]:
    """
    Fraction of matched pairs where severity agrees exactly (case-insensitive).
    Returns (score, match_count).
    """
    if not pairs:
        return 0.0, 0

    matches = sum(
        1 for gf, af in pairs
        if (gf.get("severity") or "").lower().strip()
        == (af.get("severity") or "").lower().strip()
        and (gf.get("severity") or "").strip()
    )
    return matches / len(pairs), matches


def _calculate_metadata_score(
    agent_output: Dict[str, Any],
    ground_truth: Dict[str, Any],
    ratio_min: float = 0.5,
    ratio_max: float = 2.0,
) -> float:
    """
    Metadata quality score across three equal checks:
      1. Top-level schema correctness
      2. files_analyzed within expected ratio of ground truth
      3. Timestamp present and non-empty
    """
    score  = 0.0
    checks = 3

    # 1) Top-level schema
    required_top = {
        "project": str, "timestamp": str,
        "files_analyzed": int, "files_skipped": int,
        "total_findings": int, "findings": list,
    }
    if all(
        field in agent_output and isinstance(agent_output[field], typ)
        for field, typ in required_top.items()
    ):
        score += 1.0

    # 2) files_analyzed ratio vs ground truth
    gt_files    = ground_truth.get("files_analyzed")
    agent_files = agent_output.get("files_analyzed")
    if isinstance(gt_files, int) and isinstance(agent_files, int) and gt_files > 0:
        ratio = agent_files / gt_files
        if ratio_min <= ratio <= ratio_max:
            score += 1.0

    # 3) Timestamp presence
    timestamp = agent_output.get("timestamp")
    if isinstance(timestamp, str) and timestamp.strip():
        score += 1.0

    return score / checks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score_with_ground_truth(
    agent_output: Dict[str, Any],
    ground_truth: Dict[str, Any],
    scoring_config: Optional[ScoringConfig] = None,
) -> float:
    """
    Score agent output against ground truth using fuzzy location matching.

    Scoring breakdown:
      70%  F1 score  — precision + recall of vulnerability findings
      20%  Severity  — correct severity label on matched findings
      10%  Metadata  — schema correctness, files_analyzed ratio, timestamp

    Returns float in [0.0, 1.0]. Raises ScoringError on invalid inputs.
    """
    logger = _get_logger()
    config = scoring_config or ScoringConfig()

    try:
        _validate_dict(agent_output, "agent_output")
        _validate_dict(ground_truth, "ground_truth")

        gt_findings    = ground_truth.get("findings", [])
        agent_findings = agent_output.get("findings",  [])

        _validate_list(gt_findings,    "ground_truth.findings")
        _validate_list(agent_findings, "agent_output.findings")

        # Empty-findings edge cases
        if len(gt_findings) == 0:
            if len(agent_findings) == 0:
                logger.info("Ground truth and agent both have no findings - perfect match")
                return 1.0
            logger.warning(
                f"Agent reported {len(agent_findings)} findings but ground truth is empty"
            )
            return 0.0

        # Fuzzy matching
        pairs = _match_findings(gt_findings, agent_findings, LINE_WINDOW)

        f1, precision, recall, tp, fp, fn = _calculate_f1_metrics(
            n_gt=len(gt_findings),
            n_agent=len(agent_findings),
            n_matched=len(pairs),
        )

        logger.debug(
            f"F1 metrics - TP:{tp} FP:{fp} FN:{fn}  "
            f"precision:{precision:.3f} recall:{recall:.3f} f1:{f1:.3f}"
        )

        sev_score, sev_matches = _calculate_severity_score(pairs)
        logger.debug(
            f"Severity - {sev_matches}/{len(pairs)} matched pairs agree  "
            f"score:{sev_score:.3f}"
        )

        meta_score = _calculate_metadata_score(
            agent_output, ground_truth,
            ratio_min=config.files_analyzed_ratio_min,
            ratio_max=config.files_analyzed_ratio_max,
        )
        logger.debug(f"Metadata score: {meta_score:.3f}")

        final = (
            f1        * config.f1_weight       +
            sev_score * config.severity_weight +
            meta_score * config.metadata_weight
        )
        final = max(0.0, min(1.0, final))

        logger.info(
            f"Score:{final:.4f}  "
            f"(F1:{f1:.3f}  severity:{sev_score:.3f}  metadata:{meta_score:.3f})  "
            f"TP:{tp} FP:{fp} FN:{fn}"
        )

        return final

    except ScoringError:
        raise
    except Exception as exc:
        logger.error(f"Unexpected error in scoring: {exc}")
        raise ScoringError(f"Unexpected error: {exc}") from exc