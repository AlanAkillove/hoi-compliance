"""Selective vision-language verification policy."""
from __future__ import annotations

from typing import Sequence

import numpy as np

DEFAULT_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_SCORE_THRESHOLD = 0.25


def select_for_visual_verification(
    detection_confidences: Sequence[float] | np.ndarray,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> np.ndarray:
    """Return a boolean mask of candidates requiring CLIP verification.

    Candidates with detector confidence strictly below ``threshold`` are sent to
    CLIP and state fusion; confident candidates keep the detector prediction.
    """
    conf = np.asarray(detection_confidences, dtype=np.float64)
    return conf < float(threshold)


def selection_summary(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    total = int(mask.size)
    calls = int(mask.sum())
    return {
        "total_candidates": total,
        "selected_calls": calls,
        "call_fraction": float(calls / total) if total else 0.0,
        "saved_fraction": float(1.0 - calls / total) if total else 0.0,
    }


def apply_selective_predictions(
    direct_relations: np.ndarray,
    direct_confidences: np.ndarray,
    fused_relations: np.ndarray,
    fused_scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep direct predictions where mask is False and fused outputs where True."""
    rel = np.asarray(direct_relations, dtype=np.int8).copy()
    scores = np.asarray(direct_confidences, dtype=np.float32).copy()
    m = np.asarray(mask, dtype=bool)
    rel[m] = np.asarray(fused_relations, dtype=np.int8)[m]
    scores[m] = np.asarray(fused_scores, dtype=np.float32)[m]
    return rel, scores


def select_interval_for_visual_verification(
    detection_confidences: Sequence[float] | np.ndarray,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Interval policy: discard, verify, or keep direct by detector confidence.

    Because fused scores satisfy ``s = c * max(p, 1-p) <= c``, candidates with
    ``c < score_threshold`` can never reach the evaluation threshold even if
    CLIP would change their state, so they are discarded without CLIP encoding.
    Candidates in ``[score_threshold, confidence_threshold)`` are verified and
    candidates with ``c >= confidence_threshold`` keep the detector prediction.
    """
    conf = np.asarray(detection_confidences, dtype=np.float64)
    lower = float(score_threshold)
    upper = float(confidence_threshold)
    if lower < 0 or upper <= lower:
        raise ValueError("require 0 <= score_threshold < confidence_threshold")
    keep = conf >= upper
    verify = (conf >= lower) & (conf < upper)
    discard = conf < lower
    return {"verify": verify, "keep": keep, "discard": discard}
