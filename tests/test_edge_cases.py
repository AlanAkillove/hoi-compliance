"""Boundary-condition and property tests for HOI-Compliance core pipeline."""
from __future__ import annotations

import unittest

import numpy as np

from hoi_compliance.datasets.construction import build_relation_pairs
from hoi_compliance.datasets.schema import RELATIONS, assign_person
from hoi_compliance.fusion import (
    build_group_folds,
    evaluate_cache_predictions,
    predict_lsf,
    select_interval_for_visual_verification,
    validate_group_isolation,
)
from hoi_compliance.fusion.learned_state_fusion import BinaryLinearModel


def _dummy_artifact(dim: int = 8) -> dict:
    """Create a deterministic, valid JSON-compatible LSF artifact without fitting."""
    probe = BinaryLinearModel(
        mean=np.zeros(dim, dtype=np.float64),
        scale=np.ones(dim, dtype=np.float64),
        coef=np.linspace(-0.5, 0.5, dim, dtype=np.float64),
        intercept=0.1,
    )
    fusion = BinaryLinearModel(
        mean=np.zeros(13, dtype=np.float64),
        scale=np.ones(13, dtype=np.float64),
        coef=np.array([0.4, 0.2, 1.2, 0.3, 1.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        intercept=-0.6,
    )
    return {
        "format": "hoi-compliance.lsf.v1",
        "relations": list(RELATIONS),
        "feature_mode": "dual",
        "probes": {"gt": {"head": probe, "torso": probe}, "detected": {"head": probe, "torso": probe}},
        "fusion": {"head": fusion, "torso": fusion},
        "metadata": {},
    }


def _make_cache(
    det_conf: list[float],
    direct_rel: list[int] | None = None,
    valid_crop: list[bool] | None = None,
    emb_dim: int = 8,
    seed: int = 42,
) -> dict:
    n = len(det_conf)
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n, emb_dim)).astype(np.float32) if n else np.zeros((0, emb_dim), dtype=np.float32)
    if n:
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)
    rel = direct_rel if direct_rel is not None else [0] * n
    vc = valid_crop if valid_crop is not None else [True] * n
    return {
        "clip_emb": emb,
        "valid_crop": np.asarray(vc, dtype=bool),
        "image_idx": np.zeros(n, dtype=np.int32),
        "cand_idx": np.arange(n, dtype=np.int32),
        "group": np.zeros(n, dtype=np.int8),
        "direct_rel": np.asarray(rel, dtype=np.int8),
        "det_conf": np.asarray(det_conf, dtype=np.float32),
        "person_box": np.tile(np.array([[10.0, 10.0, 110.0, 210.0]], dtype=np.float32), (n, 1))
        if n
        else np.zeros((0, 4), dtype=np.float32),
        "gear_box": np.tile(np.array([[30.0, 15.0, 80.0, 60.0]], dtype=np.float32), (n, 1))
        if n
        else np.zeros((0, 4), dtype=np.float32),
        "img_wh": np.tile(np.array([[640.0, 480.0]], dtype=np.float32), (n, 1))
        if n
        else np.zeros((0, 2), dtype=np.float32),
        "geom": np.zeros((n, 7), dtype=np.float32),
        "gt_rel": np.full(n, -1, dtype=np.int8),
        "match_iou": np.zeros(n, dtype=np.float32),
        "file_name": np.asarray(["img_0.jpg"] * n, dtype=object),
        "image_paths": np.asarray(["img_0.jpg"], dtype=object),
        "relations": np.asarray(RELATIONS, dtype=object),
    }


class EdgeCaseTests(unittest.TestCase):
    def test_interval_exact_lower_and_upper_boundaries(self):
        # 1. c_det < 0.25 pruned; 2. c_det == 0.25 verified; 3. c_det == 0.60 bypassed
        confs = [0.2499, 0.25, 0.5999, 0.60, 0.85]
        masks = select_interval_for_visual_verification(confs, confidence_threshold=0.60, score_threshold=0.25)
        self.assertEqual(masks["discard"].tolist(), [True, False, False, False, False])
        self.assertEqual(masks["verify"].tolist(), [False, True, True, False, False])
        self.assertEqual(masks["keep"].tolist(), [False, False, False, True, True])

        cache = _make_cache(confs, direct_rel=[1, 0, 1, 1, 0])
        pred = predict_lsf(cache, _dummy_artifact(), selective_threshold=0.60, min_verify_confidence=0.25)
        self.assertEqual(pred["discard_mask"].tolist(), [True, False, False, False, False])
        self.assertEqual(pred["selected_mask"].tolist(), [False, True, True, False, False])
        self.assertEqual(float(pred["scores"][0]), 0.0)
        # 4. High-confidence candidates (>= 0.60) preserve exact detector relation and confidence
        self.assertEqual(int(pred["rel_idx"][3]), 1)
        self.assertAlmostEqual(float(pred["scores"][3]), 0.60, places=5)
        self.assertEqual(int(pred["rel_idx"][4]), 0)
        self.assertAlmostEqual(float(pred["scores"][4]), 0.85, places=5)

    def test_empty_candidate_input(self):
        # 5. Zero candidates across full / selective / interval and evaluation
        cache = _make_cache([])
        art = _dummy_artifact()
        for kwargs in [{}, {"selective_threshold": 0.6}, {"selective_threshold": 0.6, "min_verify_confidence": 0.25}]:
            pred = predict_lsf(cache, art, **kwargs)
            self.assertEqual(len(pred["rel_idx"]), 0)
            self.assertEqual(len(pred["scores"]), 0)
            self.assertEqual(int(pred["selected_mask"].sum()), 0)
            self.assertEqual(int(pred["discard_mask"].sum()), 0)
            metrics = evaluate_cache_predictions(cache, [[]], pred["rel_idx"], pred["scores"])
            self.assertEqual(metrics["macro_f1"], 0.0)
            self.assertEqual(metrics["micro_f1"], 0.0)

    def test_all_invalid_crops_fallback_without_nan(self):
        # 6. No valid crops -> raw probe probs are NaN, fusion substitutes 0.5 and yields finite scores <= c_det
        confs = [0.35, 0.45, 0.55]
        cache = _make_cache(confs, valid_crop=[False, False, False])
        pred = predict_lsf(cache, _dummy_artifact(), selective_threshold=0.60, min_verify_confidence=0.25)
        self.assertTrue(np.all(pred["selected_mask"]))
        self.assertTrue(np.all(np.isnan(pred["p_gt"])))
        self.assertTrue(np.all(np.isnan(pred["p_det"])))
        self.assertTrue(np.all(np.isfinite(pred["p_pos"])))
        self.assertTrue(np.all(np.isfinite(pred["scores"])))
        self.assertTrue(np.all(pred["scores"] <= np.asarray(confs, dtype=np.float32) + 1e-6))

    def test_all_candidates_pruned_batch(self):
        # 7. Entire batch below lower bound -> 0 selected, all discarded with score 0.0
        cache = _make_cache([0.05, 0.12, 0.24])
        pred = predict_lsf(cache, _dummy_artifact(), selective_threshold=0.60, min_verify_confidence=0.25)
        self.assertEqual(int(pred["selected_mask"].sum()), 0)
        self.assertTrue(np.all(pred["discard_mask"]))
        self.assertTrue(np.all(pred["scores"] == 0.0))

    def test_fused_score_upper_bound_property(self):
        # 8. Fixed-seed property test: fused score never exceeds detector confidence
        rng = np.random.default_rng(12345)
        n = 200
        confs = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
        rels = rng.integers(0, 2, size=n).tolist()
        cache = _make_cache(confs.tolist(), direct_rel=rels, seed=99)
        cache["geom"] = rng.normal(size=(n, 7)).astype(np.float32)
        pred = predict_lsf(cache, _dummy_artifact(), selective_threshold=None)
        self.assertTrue(np.all(pred["scores"] <= confs + 1e-6))
        self.assertTrue(np.all(pred["scores"] >= 0.5 * confs - 1e-6))

    def test_invalid_threshold_combinations_raise(self):
        # 9. Invalid threshold bounds raise clear ValueError
        cache = _make_cache([0.3, 0.5])
        art = _dummy_artifact()
        for lower, upper in [(-0.1, 0.6), (0.6, 0.6), (0.7, 0.6)]:
            with self.assertRaises(ValueError):
                select_interval_for_visual_verification([0.3, 0.5], confidence_threshold=upper, score_threshold=lower)
            with self.assertRaises(ValueError):
                predict_lsf(cache, art, selective_threshold=upper, min_verify_confidence=lower)

    def test_transitive_duplicate_chain_never_splits_folds(self):
        # 10. Transitive duplicate chains (A-B, B-C, C-D) stay in the same fold
        names = [f"img_{i:02d}.jpg" for i in range(25)]
        pairs = [
            {"a": "train/img_00.jpg", "b": "train/img_01.jpg"},
            {"a": "train/img_01.jpg", "b": "train/img_02.jpg"},
            {"a": "train/img_02.jpg", "b": "train/img_03.jpg"},
            {"a": "train/img_10.jpg", "b": "train/img_11.jpg"},
        ]
        folds = build_group_folds(names, duplicate_pairs=pairs, n_folds=5, seed=7)
        self.assertTrue(validate_group_isolation(folds, pairs))
        self.assertEqual(len({folds[f"img_{i:02d}.jpg"] for i in range(4)}), 1)

    def test_geometric_pairing_boundary_and_tie_breaking(self):
        # 11. Overlap == 0.3 accepted; 0.299 rejected when center outside; center-inside beats higher overlap
        person_a = [0.0, 0.0, 100.0, 100.0]
        # Gear width=100, height=10 -> area=1000; x in [70, 170] -> center=120 (outside), overlap=300/1000=0.3
        gear_exact = [70.0, 10.0, 170.0, 20.0]
        self.assertEqual(assign_person(gear_exact, [person_a], min_overlap=0.3), 0)
        # x in [70.2, 170.2] -> overlap=298/1000=0.298 < 0.3 and center outside -> None
        gear_below = [70.2, 10.0, 170.2, 20.0]
        self.assertIsNone(assign_person(gear_below, [person_a], min_overlap=0.3))
        # Center-inside beats strictly larger overlap whose center is outside
        person_big_overlap = [0.0, 0.0, 49.0, 100.0]   # overlap=49/100=0.49, center=50 outside
        person_center_in = [45.0, 0.0, 60.0, 100.0]    # overlap=15/100=0.15, center=50 inside
        gear = [0.0, 10.0, 100.0, 20.0]
        self.assertEqual(assign_person(gear, [person_big_overlap, person_center_in]), 1)

    def test_missing_equipment_is_never_auto_violation(self):
        # 12. Person box with no equipment boxes produces 0 relation pairs (never auto-labeled violation)
        split_data = {
            "images": [{"id": 1, "file_name": "p1.jpg", "width": 640, "height": 480}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": "person", "bbox": [50.0, 50.0, 120.0, 240.0]},
                {"id": 2, "image_id": 1, "category_id": "person", "bbox": [250.0, 60.0, 100.0, 220.0]},
            ],
        }
        pairs, stats = build_relation_pairs(split_data, split="test")
        self.assertEqual(pairs, [])
        self.assertEqual(stats.get("pairs", 0), 0)
        self.assertEqual(stats.get("rel_not_wear_helmet", 0), 0)
        self.assertEqual(stats.get("rel_not_wear_vest", 0), 0)


if __name__ == "__main__":
    unittest.main()
