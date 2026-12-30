import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hoi_compliance.datasets.schema import RELATIONS
from hoi_compliance.fusion.learned_state_fusion import fit_lsf_pipeline, save_fusion_artifact
from hoi_compliance.relations.probes import geometry_features_7

ROOT = Path(__file__).resolve().parents[1]
REL_IDX = {r: i for i, r in enumerate(RELATIONS)}


def build_tiny_cache(n_images=40, seed=11):
    rng = np.random.default_rng(seed)
    rows, gt_rows, gt_by_image = [], [], []
    for i in range(n_images):
        img_gt = []
        for gid, (pos, neg, sl) in enumerate([
            ("wear_helmet", "not_wear_helmet", slice(0, 8)),
            ("wear_vest", "not_wear_vest", slice(8, 16)),
        ]):
            true_pos = bool((i + gid) % 2 == 0)
            true_rel = pos if true_pos else neg
            direct_rel = pos if (true_pos if rng.random() > 0.2 else not true_pos) else neg
            emb = rng.normal(0, 0.1, 128).astype(np.float32)
            emb[sl] = 0.0
            emb[sl.start] = 2.0 if true_pos else -2.0
            emb /= np.linalg.norm(emb)
            pb, gb = [0.0, 0.0, 100.0, 200.0], [20.0, 20.0 + 80 * gid, 60.0, 60.0 + 80 * gid]
            rows.append({
                "image_idx": i, "group": gid, "direct_rel": REL_IDX[direct_rel],
                "gt_rel": REL_IDX[true_rel], "det_conf": float(rng.uniform(0.2, 0.9)),
                "valid_crop": True, "clip_emb": emb, "person_box": np.asarray(pb, np.float32),
                "gear_box": np.asarray(gb, np.float32), "geom": geometry_features_7(pb, gb),
                "file_name": f"tiny_{i:03d}.jpg",
            })
            for rel, sign in [(pos, 1.0), (neg, -1.0)]:
                ge = rng.normal(0, 0.1, 128).astype(np.float32)
                ge[sl] = 0.0
                ge[sl.start] = 2.0 * sign
                ge /= np.linalg.norm(ge)
                gt_rows.append((f"tiny_{i:03d}.jpg", rel, ge))
            img_gt.append({
                "person_box": pb, "gear_box": gb, "relation": true_rel,
                "group": "head" if gid == 0 else "torso",
            })
        gt_by_image.append(img_gt)
    paths = [f"tiny_{i:03d}.jpg" for i in range(n_images)]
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
        "image_paths": np.asarray(paths),
        "relations": np.asarray(RELATIONS),
    }
    gt_cache = {
        "split": np.asarray(["train"] * len(gt_rows)),
        "relation": np.asarray([x[1] for x in gt_rows]),
        "gear_emb": np.stack([x[2] for x in gt_rows]).astype(np.float32),
        "file_name": np.asarray([x[0] for x in gt_rows]),
    }
    return cache, gt_cache, gt_by_image


class TestComplianceCLI(unittest.TestCase):
    def test_cli_modes_with_synthetic_cache(self):
        cache, gt_cache, gt_by_image = build_tiny_cache()
        artifact = fit_lsf_pipeline(cache, gt_cache, n_folds=5, fold_seed=0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cand_path = td / "candidates.npz"
            np.savez_compressed(cand_path, **cache)
            model_path = td / "fusion.json"
            save_fusion_artifact(artifact, model_path)
            gt_path = td / "gt.json"
            gt_path.write_text(json.dumps(gt_by_image))
            for mode in ["detector", "full-lsf", "selective-lsf", "interval-selective-lsf"]:
                out_path = td / f"{mode}.json"
                cmd = [
                    sys.executable, str(ROOT / "scripts/evaluate/evaluate_compliance.py"),
                    "--mode", mode, "--candidates", str(cand_path),
                    "--ground-truth", str(gt_path), "--output", str(out_path),
                ]
                if mode != "detector":
                    cmd += ["--fusion-model", str(model_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                out = json.loads(out_path.read_text())
                self.assertIn("metrics", out)
                self.assertAlmostEqual(out["metrics"]["macro_f1"] > 0.0, True)
                if mode == "detector":
                    self.assertEqual(out["clip_usage"]["clip_calls"], 0)
                elif mode == "full-lsf":
                    self.assertEqual(out["clip_usage"]["call_fraction"], 1.0)
                else:
                    self.assertLessEqual(out["clip_usage"]["call_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
