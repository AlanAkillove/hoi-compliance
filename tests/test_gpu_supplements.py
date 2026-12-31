"""CPU unit tests for GPU supplementary analysis utilities (real-case mining & sweeps)."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hoi_compliance.datasets.schema import RELATIONS
from hoi_compliance.fusion.learned_state_fusion import BinaryLinearModel

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestGpuSupplements(unittest.TestCase):
    def test_mine_real_cases_covers_all_six_regimes_and_renders_anonymized_png(self):
        mod = _load_script_module("scripts/analyze/mine_real_cases.py", "mine_real_cases")

        # 5 images with crafted candidates covering all 6 operating regimes
        # Image 0: detector_correct (r=0, conf=0.50) + lsf_correction (r=1, conf=0.40)
        # Image 1: lsf_over_correction (r=2, conf=0.45) + high_conf_bypass avoiding over-correction (r=3, conf=0.75)
        # Image 2: missed_equipment (no candidate matching GT)
        # Image 3: occlusion_or_crowd (2 overlapping persons)
        p0 = [10.0, 10.0, 110.0, 210.0]
        g0 = [35.0, 15.0, 85.0, 60.0]
        p1 = [150.0, 10.0, 250.0, 210.0]
        g1 = [175.0, 15.0, 225.0, 60.0]
        p_ov1 = [20.0, 20.0, 140.0, 220.0]
        p_ov2 = [80.0, 25.0, 200.0, 225.0]
        g_ov1 = [45.0, 25.0, 95.0, 65.0]
        g_ov2 = [110.0, 30.0, 160.0, 70.0]

        gt_by_image = [
            [{"person_box": p0, "gear_box": g0, "relation": "wear_helmet"},
             {"person_box": p1, "gear_box": g1, "relation": "not_wear_helmet"}],
            [{"person_box": p0, "gear_box": g0, "relation": "wear_vest"},
             {"person_box": p1, "gear_box": g1, "relation": "wear_vest"}],
            [{"person_box": p0, "gear_box": g0, "relation": "not_wear_helmet"}],
            [{"person_box": p_ov1, "gear_box": g_ov1, "relation": "wear_helmet"},
             {"person_box": p_ov2, "gear_box": g_ov2, "relation": "not_wear_helmet"}],
        ]

        # Rows: 0 (img0, p0), 1 (img0, p1), 2 (img1, p0), 3 (img1, p1), 4 (img0, low conf pruned)
        cache = {
            "image_idx": np.array([0, 0, 1, 1, 0], dtype=np.int32),
            "det_conf": np.array([0.50, 0.40, 0.45, 0.75, 0.15], dtype=np.float32),
            "person_box": np.array([p0, p1, p0, p1, p0], dtype=np.float32),
            "gear_box": np.array([g0, g1, g0, g1, g0], dtype=np.float32),
            "img_wh": np.tile(np.array([[640.0, 480.0]], dtype=np.float32), (5, 1)),
            "image_paths": np.array(["im0.jpg", "im1.jpg", "im2.jpg", "im3.jpg"], dtype=object),
            "relations": np.array(RELATIONS, dtype=object),
        }
        # RELATIONS = ("wear_helmet", "not_wear_helmet", "wear_vest", "not_wear_vest")
        pred_det = {
            "rel_idx": np.array([0, 0, 2, 2, 1], dtype=np.int8),
            "scores": np.array([0.50, 0.40, 0.45, 0.75, 0.15], dtype=np.float32),
            "selected_mask": np.zeros(5, dtype=bool),
            "discard_mask": np.zeros(5, dtype=bool),
        }
        pred_full = {
            "rel_idx": np.array([0, 1, 3, 3, 1], dtype=np.int8),  # flips r=2 and r=3 to wrong state 3
            "scores": np.array([0.46, 0.36, 0.40, 0.65, 0.12], dtype=np.float32),
            "selected_mask": np.ones(5, dtype=bool),
            "discard_mask": np.zeros(5, dtype=bool),
        }
        pred_sel = {
            "rel_idx": np.array([0, 1, 3, 2, 1], dtype=np.int8),  # bypasses r=3 -> keeps 2!
            "scores": np.array([0.46, 0.36, 0.40, 0.75, 0.12], dtype=np.float32),
            "selected_mask": np.array([True, True, True, False, True], dtype=bool),
            "discard_mask": np.zeros(5, dtype=bool),
        }
        pred_int = {
            "rel_idx": np.array([0, 1, 3, 2, 1], dtype=np.int8),
            "scores": np.array([0.46, 0.36, 0.40, 0.75, 0.0], dtype=np.float32),
            "selected_mask": np.array([True, True, True, False, False], dtype=bool),
            "discard_mask": np.array([False, False, False, False, True], dtype=bool),
        }

        manifest = mod.mine_cases(cache, gt_by_image, pred_det, pred_full, pred_sel, pred_int)
        self.assertEqual(manifest["missing_categories"], [])
        self.assertEqual(
            set(manifest["cases"].keys()),
            {"detector_correct", "lsf_correction", "lsf_over_correction",
             "high_conf_bypass", "missed_equipment", "occlusion_or_crowd"},
        )
        # Selective vs Interval must have identical above-threshold masks, labels, and scores
        agr = manifest["candidate_agreement"]["selective_vs_interval"]
        self.assertTrue(agr["identical_above_threshold_mask"])
        self.assertTrue(agr["identical_above_threshold_labels"])
        self.assertTrue(agr["identical_above_threshold_scores"])

        if importlib.util.find_spec("matplotlib") is not None:
            with tempfile.TemporaryDirectory() as tmp:
                out_png = Path(tmp) / "anonymized_cases.png"
                mod.render_anonymized_cases(manifest, out_png)
                self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)

    def test_sweep_thresholds_runs_and_preserves_counts(self):
        mod = _load_script_module("scripts/analyze/sweep_thresholds.py", "sweep_thresholds")
        n = 6
        probe = BinaryLinearModel(np.zeros(4), np.ones(4), np.ones(4) * 0.1, 0.0)
        fusion = BinaryLinearModel(np.zeros(13), np.ones(13), np.ones(13) * 0.1, 0.0)
        artifact = {
            "format": "hoi-compliance.lsf.v1",
            "relations": list(RELATIONS),
            "feature_mode": "dual",
            "probes": {"gt": {"head": probe, "torso": probe}, "detected": {"head": probe, "torso": probe}},
            "fusion": {"head": fusion, "torso": fusion},
            "metadata": {},
        }
        cache = {
            "clip_emb": np.ones((n, 4), dtype=np.float32) * 0.5,
            "valid_crop": np.ones(n, dtype=bool),
            "image_idx": np.zeros(n, dtype=np.int32),
            "cand_idx": np.arange(n, dtype=np.int32),
            "group": np.zeros(n, dtype=np.int8),
            "direct_rel": np.zeros(n, dtype=np.int8),
            "det_conf": np.array([0.10, 0.20, 0.35, 0.45, 0.55, 0.80], dtype=np.float32),
            "person_box": np.tile(np.array([[10.0, 10.0, 110.0, 210.0]], dtype=np.float32), (n, 1)),
            "gear_box": np.tile(np.array([[30.0, 15.0, 80.0, 60.0]], dtype=np.float32), (n, 1)),
            "img_wh": np.tile(np.array([[640.0, 480.0]], dtype=np.float32), (n, 1)),
            "geom": np.zeros((n, 7), dtype=np.float32),
            "image_paths": np.array(["im0.jpg"], dtype=object),
            "relations": np.array(RELATIONS, dtype=object),
        }
        gt = [[{"person_box": [10.0, 10.0, 110.0, 210.0], "gear_box": [30.0, 15.0, 80.0, 60.0], "relation": "wear_helmet"}]]
        res = mod.run_sweep(cache, gt, artifact, taus=[0.40, 0.60], threshold=0.25)
        self.assertEqual(len(res["selective_sweep"]), 2)
        self.assertEqual(len(res["interval_sweep"]), 2)
        # At tau=0.60: det_conf < 0.60 has 5 rows; interval [0.25, 0.60) has 3 rows and 2 pruned
        self.assertEqual(res["selective_sweep"][1]["encoded_crops"], 5)
        self.assertEqual(res["interval_sweep"][1]["encoded_crops"], 3)
        self.assertEqual(res["interval_sweep"][1]["pruned_candidates"], 2)


if __name__ == "__main__":
    unittest.main()
