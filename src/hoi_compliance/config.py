"""Configuration defaults for compliance-relation experiments."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class RelationEvaluationConfig:
    """Protocol used for the reported four-class compliance relation metrics."""

    relations: Sequence[str] = (
        "wear_helmet",
        "not_wear_helmet",
        "wear_vest",
        "not_wear_vest",
    )
    iou_threshold: float = 0.5
    score_threshold: float = 0.25
    bootstrap_samples: int = 2000
    bootstrap_seed: int = 7


@dataclass
class FusionConfig:
    """Defaults for Learned State Fusion training and inference."""

    probe_regularization: float = 0.03
    fusion_regularization: float = 0.5
    n_folds: int = 5
    fold_seed: int = 0
    selective_confidence_threshold: float = 0.6
    feature_mode: str = "dual"
