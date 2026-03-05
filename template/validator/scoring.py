"""
Production-grade scoring module for evaluating agent findings against ground truth.

This module provides F1-score based evaluation with severity accuracy and metadata
quality metrics. Designed for high-reliability validator environments.
"""

import json
import logging
from typing import Dict, Any, List, Set, Tuple
from dataclasses import dataclass

try:
    import bittensor as bt
    BITTENSOR_AVAILABLE = True
except ImportError:
    BITTENSOR_AVAILABLE = False
    logging.warning("bittensor not available - using standard logging")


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


def _get_logger():
    """Get bittensor logger if available, otherwise use standard logging."""
    if BITTENSOR_AVAILABLE:
        return bt.logging
    return logging


def _validate_dict(obj: Any, field_name: str) -> None:
    """Validate that an object is a dictionary."""
    if not isinstance(obj, dict):
        raise ScoringError(f"{field_name} must be a dictionary, got {type(obj).__name__}")


def _validate_list(obj: Any, field_name: str) -> None:
    """Validate that an object is a list."""
    if not isinstance(obj, list):
        raise ScoringError(f"{field_name} must be a list, got {type(obj).__name__}")


def _build_finding_map(findings: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Build a map of findings indexed by ID or title.
    
    Raises:
        ScoringError: If findings list is invalid.
    """
    _validate_list(findings, "findings")
    
    finding_map = {}
    for idx, finding in enumerate(findings):
        if not isinstance(finding, dict):
            raise ScoringError(f"Finding at index {idx} is not a dictionary")
        
        # Use id first, then title, then index
        finding_id = finding.get("id") or finding.get("title") or str(idx)
        
        if not finding_id:
            raise ScoringError(f"Finding at index {idx} has no id or title")
        
        finding_map[finding_id] = finding
    
    return finding_map


def _calculate_f1_metrics(
    gt_ids: Set[str],
    agent_ids: Set[str],
) -> Tuple[float, float, float, int, int, int]:
    """
    Calculate F1 score, precision, and recall.
    
    Returns:
        Tuple of (f1_score, precision, recall, tp, fp, fn)
    """
    true_positives = len(gt_ids & agent_ids)
    false_positives = len(agent_ids - gt_ids)
    false_negatives = len(gt_ids - agent_ids)
    
    # Calculate precision
    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0.0
    )
    
    # Calculate recall
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0.0
    )
    
    # Calculate F1
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    
    return f1_score, precision, recall, true_positives, false_positives, false_negatives


def _calculate_severity_score(
    gt_map: Dict[str, Dict[str, Any]],
    agent_map: Dict[str, Dict[str, Any]],
    matching_ids: Set[str],
) -> Tuple[float, int]:
    """
    Calculate accuracy of severity classifications.
    
    Returns:
        Tuple of (severity_score, severity_matches)
    """
    severity_matches = 0
    
    for finding_id in matching_ids:
        gt_finding = gt_map[finding_id]
        agent_finding = agent_map[finding_id]
        
        gt_severity = (gt_finding.get("severity") or "").lower().strip()
        agent_severity = (agent_finding.get("severity") or "").lower().strip()
        
        if gt_severity and agent_severity and gt_severity == agent_severity:
            severity_matches += 1
    
    severity_score = (
        severity_matches / len(matching_ids)
        if len(matching_ids) > 0
        else 0.0
    )
    
    return severity_score, severity_matches


def _calculate_metadata_score(
    agent_output: Dict[str, Any],
    ground_truth: Dict[str, Any],
) -> float:
    """
    Calculate metadata quality score.
    
    Evaluates:
    - files_analyzed count (within 0.5-2.0x ratio)
    - timestamp presence and validity
    """
    metadata_score = 0.0
    metadata_checks = 0
    
    # Check files_analyzed
    gt_files = ground_truth.get("files_analyzed")
    agent_files = agent_output.get("files_analyzed")
    
    if isinstance(gt_files, int) and isinstance(agent_files, int) and gt_files > 0:
        ratio = agent_files / gt_files
        if 0.5 <= ratio <= 2.0:
            metadata_score += 1.0
        metadata_checks += 1
    
    # Check timestamp
    timestamp = agent_output.get("timestamp")
    if isinstance(timestamp, str) and len(timestamp) > 0:
        metadata_score += 1.0
        metadata_checks += 1
    
    return metadata_score / metadata_checks if metadata_checks > 0 else 0.0


def score_with_ground_truth(
    agent_output: Dict[str, Any],
    ground_truth: Dict[str, Any],
) -> float:
    """
    Compare agent output against ground truth findings.
    
    Scoring Breakdown:
    - 70% F1 Score (precision + recall of findings)
    - 20% Severity Accuracy (correct severity classification)
    - 10% Metadata Quality (files analyzed, timestamps, etc.)
    
    Args:
        agent_output: Agent's output dictionary
        ground_truth: Ground truth dictionary from API
        
    Returns:
        float: Score in [0.0, 1.0]
        
    Raises:
        ScoringError: If inputs are invalid
    """
    logger = _get_logger()
    
    try:
        # Validate inputs
        _validate_dict(agent_output, "agent_output")
        _validate_dict(ground_truth, "ground_truth")
        
        # Extract and validate findings
        gt_findings = ground_truth.get("findings", [])
        agent_findings = agent_output.get("findings", [])
        
        _validate_list(gt_findings, "ground_truth.findings")
        _validate_list(agent_findings, "agent_output.findings")
        
        # Handle empty ground truth
        if len(gt_findings) == 0:
            if len(agent_findings) == 0:
                logger.info("Ground truth and agent both have no findings - perfect match")
                return 1.0
            else:
                logger.warning(
                    f"Agent reported {len(agent_findings)} findings but ground truth is empty"
                )
                return 0.0
        
        # Build finding maps
        gt_map = _build_finding_map(gt_findings)
        agent_map = _build_finding_map(agent_findings)
        
        if not gt_map:
            raise ScoringError("No valid findings extracted from ground truth")
        
        # Calculate F1 metrics
        gt_ids = set(gt_map.keys())
        agent_ids = set(agent_map.keys())
        
        f1_score, precision, recall, tp, fp, fn = _calculate_f1_metrics(gt_ids, agent_ids)
        
        logger.debug(
            f"F1 Metrics - TP: {tp}, FP: {fp}, FN: {fn}, "
            f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1_score:.3f}"
        )
        
        # Calculate severity accuracy
        matching_ids = gt_ids & agent_ids
        severity_score, severity_matches = _calculate_severity_score(
            gt_map, agent_map, matching_ids
        )
        
        logger.debug(
            f"Severity - Matches: {severity_matches}/{len(matching_ids)}, "
            f"Score: {severity_score:.3f}"
        )
        
        # Calculate metadata quality
        metadata_score = _calculate_metadata_score(agent_output, ground_truth)
        logger.debug(f"Metadata Score: {metadata_score:.3f}")
        
        # Calculate final weighted score
        final_score = (
            f1_score * 0.70 +
            severity_score * 0.20 +
            metadata_score * 0.10
        )
        
        # Clamp to [0.0, 1.0]
        final_score = max(0.0, min(1.0, final_score))
        
        logger.info(
            f"Final Score: {final_score:.4f} "
            f"(F1: {f1_score:.3f}, Severity: {severity_score:.3f}, "
            f"Metadata: {metadata_score:.3f})"
        )
        
        return final_score
    
    except ScoringError as e:
        logger.error(f"Scoring error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in scoring: {e}", exc_info=True)
        raise ScoringError(f"Unexpected error: {e}") from e