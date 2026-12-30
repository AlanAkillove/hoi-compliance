import tempfile
import unittest
from pathlib import Path

import numpy as np

from hoi_compliance.datasets.schema import RELATIONS
from hoi_compliance.fusion.cross_fitting import build_group_folds, validate_group_isolation
from hoi_compliance.fusion.learned_state_fusion import (
    detector_only_predictions, evaluate_cache_predictions, fit_binary_probe,
    fit_lsf_pipeline, fusion_feature_matrix, load_fusion_artifact, predict_lsf,
    predictions_to_candidates, save_fusion_artifact,
)
from hoi_compliance.relations.probes import geometry_features_7

REL_IDX = {r: i for i, r in enumerate(RELATIONS)}


def make_synthetic(n_images=80, seed=3):
    rng = np.random.default_rng(seed)
    rows, gt_rows, gt_by_image = [], [], []
    for i in range(n_images):
        gt_img = []
        for gid, (pos, neg, sl) in enumerate([
            ("wear_helmet", "not_wear_helmet", slice(0, 8)),
            ("wear_vest", "not_wear_vest", slice(8, 16)),
        ]):
            true_pos = bool((i + gid) % 2 == 0)
            true_rel = pos if true_pos else neg
            direct_pos = true_pos if rng.random() > 0.3 else (not true_pos)
            direct_rel = pos if direct_pos else neg
            emb = rng.normal(0, 0.1, 256).astype(np.float32)
            emb[sl] = 0.0
            emb[sl.start] = 2.0 if true_pos else -2.0
            emb /= np.linalg.norm(emb)
            pb = [0.0, 0.0, 100.0, 200.0]
            gb = [20.0, 20.0 + 80 * gid, 60.0, 60.0 + 80 * gid]
            rows.append({
                "image_idx": i, "group": gid, "direct_rel": REL_IDX[direct_rel],
                "gt_rel": REL_IDX[true_rel], "det_conf": float(rng.uniform(0.2, 0.9)),
                "valid_crop": True, "clip_emb": emb, "person_box": np.asarray(pb, np.float32),
                "gear_box": np.asarray(gb, np.float32), "geom": geometry_features_7(pb, gb),
                "file_name": f"img_{i:03d}.jpg",
            })
            for rel, sign in [(pos, 1.0), (neg, -1.0)]:
                ge = rng.normal(0, 0.1, 256).astype(np.float32)
                ge[sl] = 0.0
                ge[sl.start] = 2.0 * sign
                ge /= np.linalg.norm(ge)
                gt_rows.append((f"img_{i:03d}.jpg", rel, ge))
            gt_img.append({
                "person_box": pb, "gear_box": gb, "relation": true_rel,
                "group": "head" if gid == 0 else "torso",
            })
        gt_by_image.append(gt_img)
    cache = {
        "clip_emb": np.stack([r["clip_emb"] for r in rows]).astype(np.float32),
        "valid_crop": np.asarray([r["valid_crop"] for r in rows], bool),
        "image_idx": np.asarray([r["image_idx"] for r in rows], np.int32),
        "group": np.asarray([r["group"] for r in rows], np.int8),
        "direct_rel": np.asarray([r["direct_rel"] for r in rows], np.int8),
        "gt_rel": np.asarray([r["gt_rel"] for r in rows], np.int8),
        "det_conf": np.asarray([r["det_conf"] for r in rows], np.float32),
        "person_box": np.stack([r["person_box"] for r in rows]).astype(np.float32),
        "gear_box": np.stack([r["gear_box"] for r in rows]).astype(np.float32),
        "geom": np.stack([r["geom"] for r in rows]).astype(np.float32),
        "file_name": np.asarray([r["file_name"] for r in rows]),
        "image_paths": np.asarray([f"img_{i:03d}.jpg" for i in range(n_images)]),
        "relations": np.asarray(RELATIONS),
    }
    gt_cache = {
        "split": np.asarray(["train"] * len(gt_rows)),
        "relation": np.asarray([x[1] for x in gt_rows]),
        "gear_emb": np.stack([x[2] for x in gt_rows]).astype(np.float32),
        "file_name": np.asarray([x[0] for x in gt_rows]),
    }
    return cache, gt_cache, gt_by_image


class TestFusionCore(unittest.TestCase):
    def test_binary_probe_probability_and_geometry(self):
        X = np.asarray([[0.0, 0.0], [1.0, 1.0], [10.0, 10.0], [11.0, 11.0]])
        y = [0, 0, 1, 1]
        model = fit_binary_probe(X, y, C=1.0)
        probs = model.positive_probability(X)
        self.assertGreater(probs[2], 0.5)
        self.assertLess(probs[0], 0.5)
        self.assertEqual(model.to_dict()["type"], "standardized_binary_logistic")
        g = geometry_features_7([0, 0, 100, 200], [20, 20, 60, 60])
        self.assertEqual(g.shape, (7,))

    def test_fusion_feature_matrix_modes(self):
        cache, _, _ = make_synthetic(4)
        rows = np.arange(8)
        p_gt = np.linspace(0, 1, 8)
        p_det = np.linspace(1, 0, 8)
        self.assertEqual(fusion_feature_matrix(cache, rows, p_gt, p_det, "dual").shape, (8, 13))
        self.assertEqual(fusion_feature_matrix(cache, rows, p_gt, p_det, "gt").shape, (8, 11))
        self.assertEqual(fusion_feature_matrix(cache, rows, p_gt, p_det, "det").shape, (8, 11))
        self.assertEqual(fusion_feature_matrix(cache, rows, p_gt, p_det, "none").shape, (8, 9))

    def test_group_folds_keep_duplicates_together(self):
        names = [f"img_{i}.jpg" for i in range(10)]
        dups = [{"a": "img_0.jpg", "b": "img_1.jpg"}]
        fold_of = build_group_folds(names, dups, n_folds=5, seed=0)
        self.assertEqual(fold_of["img_0.jpg"], fold_of["img_1.jpg"])
        self.assertTrue(validate_group_isolation(fold_of, dups))
        self.assertEqual(set(fold_of), set(names))

    def test_pipeline_save_load_and_selective_mask(self):
        cache, gt_cache, gt_by_image = make_synthetic(80)
        artifact = fit_lsf_pipeline(cache, gt_cache, n_folds=5, fold_seed=0)
        self.assertIn("gt_seen_acc", artifact["metadata"]["probe_train_seen_vs_oof"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fusion.json"
            save_fusion_artifact(artifact, path)
            loaded = load_fusion_artifact(path)
            self.assertIn("head", loaded["fusion"])
        det = detector_only_predictions(cache)
        full = predict_lsf(cache, artifact, selective_threshold=None)
        sel = predict_lsf(cache, artifact, selective_threshold=0.6)
        self.assertTrue(full["selected_mask"].all())
        np.testing.assert_array_equal(sel["selected_mask"], cache["det_conf"] < 0.6)
        # high-confidence candidates keep direct predictions in selective mode
        hi = ~(cache["det_conf"] < 0.6)
        np.testing.assert_array_equal(sel["rel_idx"][hi], cache["direct_rel"][hi])
        np.testing.assert_allclose(sel["scores"][hi], cache["det_conf"][hi])
        # synthetic LSF should improve over noisy direct labels
        m_det = evaluate_cache_predictions(cache, gt_by_image, det["rel_idx"], det["scores"])
        m_full = evaluate_cache_predictions(cache, gt_by_image, full["rel_idx"], full["scores"])
        self.assertGreaterEqual(m_full["macro_f1"], m_det["macro_f1"])
        cands = predictions_to_candidates(cache, full["rel_idx"], full["scores"], len(gt_by_image))
        self.assertEqual(len(cands), len(gt_by_image))

    def test_invalid_crop_fallback(self):
        cache, gt_cache, gt_by_image = make_synthetic(30)
        cache["valid_crop"][0] = False
        artifact = fit_lsf_pipeline(cache, gt_cache, n_folds=5, fold_seed=0)
        out = predict_lsf(cache, artifact, selective_threshold=None)
        self.assertTrue(np.isfinite(out["scores"]).all())
        self.assertTrue(np.isnan(out["p_gt"][0]))


if __name__ == "__main__":
    unittest.main()
