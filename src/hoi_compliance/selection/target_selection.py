"""Unlabeled target-domain image selection heuristics for low-label adaptation."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..datasets.schema import GEAR_TO_RELATION, HEAD_RELATIONS, assign_person, relation_group

DEFAULT_CONF_THRESHOLD = 0.25


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def compute_image_selection_features(
    detections: Sequence[dict],
    probe_pos_probabilities: Sequence[tuple[float, int]] | None = None,
    min_person_conf: float = DEFAULT_CONF_THRESHOLD,
) -> dict:
    """Compute state uncertainty and relation anomaly for one image.

    ``detections`` contains dicts with ``class_name`` (person/helmet/no_helmet/
    vest/no_vest), ``box`` [x1,y1,x2,y2], and ``confidence``.
    ``probe_pos_probabilities`` optionally lists (p_positive, direct_is_positive)
    for detected equipment candidates to compute YOLO-CLIP disagreement.
    """
    persons = [d for d in detections if d["class_name"] == "person" and float(d["confidence"]) >= min_person_conf]
    person_boxes = [d["box"] for d in persons]
    gears = [d for d in detections if GEAR_TO_RELATION.get(d["class_name"]) is not None]
    if not person_boxes:
        u, r = 1.0, 1.0
    else:
        slot_u, slot_r = [], []
        for pb in person_boxes:
            for group_name, relset in [("head", HEAD_RELATIONS), ("torso", {"wear_vest", "not_wear_vest"})]:
                assigned = []
                for d in gears:
                    rel = GEAR_TO_RELATION[d["class_name"]]
                    if relation_group(rel) != group_name:
                        continue
                    if assign_person(d["box"], [pb]) == 0:
                        assigned.append((rel, float(d["confidence"])))
                if not assigned:
                    slot_u.append(1.0)
                    slot_r.append(1.0)
                else:
                    slot_u.append(1.0 - max(c for _, c in assigned))
                    pos = any(rel.startswith("wear_") and not rel.startswith("not_") for rel, _ in assigned)
                    neg = any(rel.startswith("not_wear_") for rel, _ in assigned)
                    slot_r.append(1.0 if (pos and neg) else 0.0)
        u = float(np.mean(slot_u))
        r = float(np.mean(slot_r))
    if probe_pos_probabilities:
        vals = []
        for p_pos, direct_pos in probe_pos_probabilities:
            p = float(np.clip(p_pos, 0.0, 1.0))
            vals.append((1.0 - p) if direct_pos else p)
        d = float(np.mean(vals))
    else:
        d = 0.0
    return {
        "uncertainty": u,
        "relation_anomaly": r,
        "disagreement": d,
        "n_persons": len(person_boxes),
        "n_gear": len(gears),
    }


def select_random(n_items: int, k: int, seed: int = 0) -> list[int]:
    if not (0 <= k <= n_items):
        raise ValueError("k must be within [0, n_items]")
    return np.random.default_rng(seed).choice(n_items, size=k, replace=False).tolist()


def select_topk(score: Sequence[float], k: int) -> list[int]:
    score = np.asarray(score, dtype=np.float64)
    if not (0 <= k <= len(score)):
        raise ValueError("k must be within [0, n_items]")
    return np.argsort(-score, kind="stable")[:k].tolist()


def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    e = np.asarray(embeddings, dtype=np.float32)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def select_k_center(embeddings: np.ndarray, k: int) -> list[int]:
    """Deterministic greedy k-center selection in cosine distance."""
    emb = _normalize_embeddings(embeddings)
    n = len(emb)
    if not (1 <= k <= n):
        raise ValueError("k must be within [1, n_items]")
    centroid = emb.mean(axis=0)
    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-9)
    first = int(np.argmax(1.0 - emb @ centroid))
    selected = [first]
    max_sim = emb @ emb[first]
    while len(selected) < k:
        dist = 1.0 - max_sim
        dist[selected] = -np.inf
        nxt = int(np.argmax(dist))
        selected.append(nxt)
        max_sim = np.maximum(max_sim, emb @ emb[nxt])
    return selected


def select_greedy_diversity(
    static_score: Sequence[float],
    embeddings: np.ndarray,
    k: int,
) -> list[int]:
    """Greedy score = static_score + diversity (1 - max cosine similarity)."""
    emb = _normalize_embeddings(embeddings)
    score = np.asarray(static_score, dtype=np.float64)
    n = len(score)
    if not (1 <= k <= n):
        raise ValueError("k must be within [1, n_items]")
    selected: list[int] = []
    max_sim: np.ndarray | None = None
    for _ in range(k):
        div = np.ones(n) if max_sim is None else 1.0 - max_sim
        s = score + div
        s[selected] = -np.inf
        choice = int(np.argmax(s))
        selected.append(choice)
        sim = emb @ emb[choice]
        max_sim = sim if max_sim is None else np.maximum(max_sim, sim)
    return selected


def select_equal_box_prefix(order: Sequence[int], boxes_per_item: Sequence[int], target_boxes: int) -> list[int]:
    """Take a ranked prefix until the next image would exceed the box budget."""
    chosen: list[int] = []
    total = 0
    for idx in order:
        b = int(boxes_per_item[idx])
        if total + b > target_boxes:
            break
        chosen.append(int(idx))
        total += b
    return chosen


def selection_cost_summary(selected_indices: Sequence[int], attributes: dict[str, Sequence[int]]) -> dict:
    idx = np.asarray(selected_indices, dtype=int)
    return {k: int(np.asarray(v, dtype=int)[idx].sum()) for k, v in attributes.items()}
