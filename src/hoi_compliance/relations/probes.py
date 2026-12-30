"""Linear probes, geometry features, and open-vocabulary helpers for CLIP crops."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def geometry_features_7(person_box: Sequence[float], gear_box: Sequence[float]) -> np.ndarray:
    """Seven relative geometry features used by Learned State Fusion."""
    pb = np.asarray(person_box, dtype=np.float64)
    gb = np.asarray(gear_box, dtype=np.float64)
    pw, ph = max(pb[2] - pb[0], 1e-6), max(pb[3] - pb[1], 1e-6)
    pcx, pcy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
    gcx, gcy = (gb[0] + gb[2]) / 2.0, (gb[1] + gb[3]) / 2.0
    ga = max((gb[2] - gb[0]) * (gb[3] - gb[1]), 1e-6)
    pa = max(pw * ph, 1e-6)
    ix1, iy1 = max(pb[0], gb[0]), max(pb[1], gb[1])
    ix2, iy2 = min(pb[2], gb[2]), min(pb[3], gb[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return np.asarray([
        (gcx - pcx) / pw,
        (gcy - pcy) / ph,
        (gb[2] - gb[0]) / pw,
        (gb[3] - gb[1]) / ph,
        ga / pa,
        inter / ga,
        inter / pa,
    ], dtype=np.float32)


def geometry_features_12(
    person_box: Sequence[float],
    gear_box: Sequence[float],
    image_width: float,
    image_height: float,
) -> np.ndarray:
    """Twelve geometry/context features used in crop-level relation probing."""
    pb = np.asarray(person_box, dtype=np.float64)
    gb = np.asarray(gear_box, dtype=np.float64)
    pcx, pcy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
    gcx, gcy = (gb[0] + gb[2]) / 2.0, (gb[1] + gb[3]) / 2.0
    pw, ph = max(pb[2] - pb[0], 1e-6), max(pb[3] - pb[1], 1e-6)
    gw, gh = max(gb[2] - gb[0], 1e-6), max(gb[3] - gb[1], 1e-6)
    ix1, iy1 = max(pb[0], gb[0]), max(pb[1], gb[1])
    ix2, iy2 = min(pb[2], gb[2]), min(pb[3], gb[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    pa, ga = pw * ph, gw * gh
    w = max(float(image_width), 1e-6)
    h = max(float(image_height), 1e-6)
    return np.asarray([
        (gcx - pcx) / pw, (gcy - pcy) / ph, gw / pw, gh / ph, ga / pa,
        inter / ga, inter / pa, inter / max(pa + ga - inter, 1e-6),
        gw / w, gh / h, gw / gh, pw / ph,
    ], dtype=np.float32)


@dataclass
class BinaryLinearModel:
    """Standardized binary logistic model with JSON-safe serialization."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def positive_probability(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = X.reshape(1, -1) if X.ndim == 1 else X
        z = ((X - self.mean) / np.where(self.scale == 0, 1.0, self.scale)) @ self.coef + self.intercept
        return _sigmoid(z)

    def to_dict(self) -> dict:
        return {
            "type": "standardized_binary_logistic",
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
            "coef": self.coef.astype(float).tolist(),
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BinaryLinearModel":
        if d.get("type") != "standardized_binary_logistic":
            raise ValueError("unsupported linear model type")
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
        )


@dataclass
class MultiClassLinearProbe:
    """Standardized multinomial logistic probe with JSON-safe serialization."""

    classes: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = X.reshape(1, -1) if X.ndim == 1 else X
        Xs = (X - self.mean) / np.where(self.scale == 0, 1.0, self.scale)
        logits = Xs @ self.coef.T + self.intercept
        if len(self.classes) == 2 and logits.shape[1] == 1:
            positive = _sigmoid(logits)
            return np.column_stack((1.0 - positive, positive))
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)

    def predict(self, X: np.ndarray) -> np.ndarray:
        prob = self.predict_proba(X)
        return np.asarray([self.classes[int(i)] for i in np.argmax(prob, axis=1)])

    def to_dict(self) -> dict:
        return {
            "type": "standardized_multiclass_logistic",
            "classes": list(self.classes),
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
            "coef": self.coef.astype(float).tolist(),
            "intercept": self.intercept.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MultiClassLinearProbe":
        if d.get("type") != "standardized_multiclass_logistic":
            raise ValueError("unsupported linear probe type")
        return cls(
            classes=list(d["classes"]),
            mean=np.asarray(d["mean"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=np.asarray(d["intercept"], dtype=np.float64),
        )


def fit_binary_probe(X: np.ndarray, y_positive: Sequence[int | bool], C: float = 0.03) -> BinaryLinearModel:
    """Fit a class-balanced standardized binary logistic probe."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y_positive, dtype=np.int64)
    if len(np.unique(y)) < 2:
        raise ValueError("binary probe requires both classes")
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = LogisticRegression(max_iter=5000, C=C, class_weight="balanced")
    clf.fit(Xs, y)
    # classes_ is [0, 1]; coefficient row belongs to the positive class 1.
    return BinaryLinearModel(
        mean=scaler.mean_.astype(np.float64),
        scale=scaler.scale_.astype(np.float64),
        coef=clf.coef_[0].astype(np.float64),
        intercept=float(clf.intercept_[0]),
    )


def fit_multiclass_probe(X: np.ndarray, labels: Sequence[str], C: float = 1.0) -> MultiClassLinearProbe:
    """Fit a class-balanced standardized multinomial logistic probe."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        raise ValueError("multiclass probe requires at least two classes")
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = LogisticRegression(max_iter=5000, C=C, class_weight="balanced")
    clf.fit(Xs, labels)
    return MultiClassLinearProbe(
        classes=[str(c) for c in clf.classes_.tolist()],
        mean=scaler.mean_.astype(np.float64),
        scale=scaler.scale_.astype(np.float64),
        coef=clf.coef_.astype(np.float64),
        intercept=clf.intercept_.astype(np.float64),
    )


def zero_shot_classify(image_features: np.ndarray, text_features: np.ndarray, class_names: Sequence[str]) -> list[str]:
    """Cosine-similarity zero-shot classification for L2-normalized features.

    ``text_features`` may contain one or more prompt embeddings per class; pass
    one embedding per class or pre-averaged class prototypes with matching
    length ``len(class_names)``.
    """
    img = np.asarray(image_features, dtype=np.float32)
    txt = np.asarray(text_features, dtype=np.float32)
    img = img / np.maximum(np.linalg.norm(img, axis=1, keepdims=True), 1e-9)
    txt = txt / np.maximum(np.linalg.norm(txt, axis=1, keepdims=True), 1e-9)
    if len(txt) != len(class_names):
        raise ValueError("text_features must have one prototype per class")
    logits = img @ txt.T
    return [class_names[int(i)] for i in np.argmax(logits, axis=1)]


def few_shot_indices(labels: Sequence[str], k_per_class: int, seed: int = 0) -> np.ndarray:
    """Select up to ``k_per_class`` labeled crops per class deterministically."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    idx = []
    for cls in sorted(set(labels.tolist())):
        pool = np.where(labels == cls)[0]
        rng.shuffle(pool)
        idx.extend(pool[:k_per_class].tolist())
    return np.asarray(sorted(idx), dtype=np.int64)


def probe_feature_matrix(features: dict, cohort: str = "unary") -> np.ndarray:
    """Build CLIP feature matrices for crop-level relation probes."""
    gear = np.asarray(features["gear_emb"], dtype=np.float32)
    if cohort == "unary":
        return gear
    person = np.asarray(features["person_emb"], dtype=np.float32)
    if cohort == "pair":
        return np.concatenate([gear, person], axis=1)
    if cohort == "pair_geometry":
        geom = np.asarray(features["geom"], dtype=np.float32)
        return np.concatenate([gear, person, geom], axis=1)
    raise ValueError(f"unknown cohort: {cohort}")
