import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def _load_script(relpath: str):
    path = ROOT / relpath
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRepositoryPackaging(unittest.TestCase):
    def test_gitignore_keeps_dataset_source_and_config(self):
        if shutil.which("git") is None:
            self.skipTest("git not available")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            shutil.copy(ROOT / ".gitignore", td / ".gitignore")
            for rel in ["configs/datasets/construction.yaml",
                        "src/hoi_compliance/datasets/__init__.py",
                        "src/hoi_compliance/datasets/construction.py",
                        "src/hoi_compliance/datasets/schema.py",
                        "datasets/dummy.txt", "data/dummy.txt"]:
                p = td / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x\n")
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            for rel in ["configs/datasets/construction.yaml",
                        "src/hoi_compliance/datasets/__init__.py",
                        "src/hoi_compliance/datasets/construction.py",
                        "src/hoi_compliance/datasets/schema.py"]:
                r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=td)
                self.assertNotEqual(r.returncode, 0, f"{rel} must not be ignored")
            for rel in ["datasets/dummy.txt", "data/dummy.txt"]:
                r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=td)
                self.assertEqual(r.returncode, 0, f"{rel} should be ignored")


class TestTrainingReportRegressions(unittest.TestCase):
    def test_missing_duplicate_pair_file_raises(self):
        from hoi_compliance.fusion.cross_fitting import load_duplicate_pairs
        self.assertEqual(load_duplicate_pairs(None), [])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_duplicate_pairs(Path(td) / "missing.json")
            path = Path(td) / "ok.json"
            path.write_text('{"strong_pairs": [{"a":"a.jpg","b":"b.jpg"}]}')
            self.assertEqual(load_duplicate_pairs(path), [{"a": "a.jpg", "b": "b.jpg"}])
            path.write_text('{"strong_pairs": [{"a":"a.jpg"}]}')
            with self.assertRaises(ValueError):
                load_duplicate_pairs(path)

    def test_binary_subset_probe(self):
        from hoi_compliance.relations.probes import fit_multiclass_probe
        x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = ["a", "a", "b", "b"]
        model = fit_multiclass_probe(x, y)
        self.assertEqual(model.predict_proba(x).shape, (4, 2))
        np.testing.assert_array_equal(model.predict(x), y)

    def test_hash_fallback_counts_upper_bits(self):
        from unittest.mock import patch
        mod = _load_script("scripts/prepare/build_duplicate_pairs.py")
        thumb = np.ones(1)
        data = [(np.uint64(0), thumb, "x"), (np.uint64(0xff << 48), thumb, "y")]
        with patch.object(np, "bitwise_count", None, create=True), patch.object(
                mod, "image_fingerprint", side_effect=data):
            self.assertEqual(mod.find_near_duplicate_pairs(["a", "b"], thumb_size=1), ([], 2, 0))

    def test_interval_lower_cannot_exceed_evaluation_threshold(self):
        from unittest.mock import patch
        import contextlib
        import io
        for name, args in [
            ("benchmark_inference", ["--yolo-model", "mock", "--output", "mock",
             "--image-list", "mock", "--relation-threshold", "0.2", "--interval-lower", "0.25"]),
            ("evaluate_compliance", ["--mode", "interval-selective-lsf", "--candidates", "mock",
             "--threshold", "0.2", "--min-verify-confidence", "0.25"]),
        ]:
            mod = _load_script(f"scripts/evaluate/{name}.py")
            err = io.StringIO()
            with patch.object(sys, "argv", [name, "--fusion-model", "mock", *args]), contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as stopped:
                    mod.main()
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("require 0 <=", err.getvalue())

    def test_interval_policy_masks(self):
        from hoi_compliance.fusion.selective import select_interval_for_visual_verification
        m = select_interval_for_visual_verification([0.1, 0.25, 0.599, 0.6, 0.9],
                                                    confidence_threshold=0.6, score_threshold=0.25)
        np.testing.assert_array_equal(m["discard"], [True, False, False, False, False])
        np.testing.assert_array_equal(m["verify"], [False, True, True, False, False])
        np.testing.assert_array_equal(m["keep"], [False, False, False, True, True])
        with self.assertRaises(ValueError):
            select_interval_for_visual_verification([0.5], 0.5, 0.5)

    def test_benchmark_metrics_empty_and_threshold(self):
        bench = _load_script("scripts/evaluate/benchmark_inference.py")
        gt = [[{"person_box": [0, 0, 100, 200], "gear_box": [10, 10, 40, 40],
                "relation": "wear_helmet", "group": "head"}]]
        empty = bench._metrics([[]], gt, 0.25)
        self.assertEqual(empty["macro_f1"], 0.0)
        self.assertEqual(empty["matched_pairs"], 0)
        cands = [[{"person_box": [0, 0, 100, 200], "gear_box": [10, 10, 40, 40],
                   "relation": "wear_helmet", "score": 0.5, "group": "head",
                   "det_conf": 0.5}]]
        m25 = bench._metrics(cands, gt, 0.25)
        m80 = bench._metrics(cands, gt, 0.80)
        self.assertEqual(m25["matched_pairs"], 1)
        self.assertGreater(m25["macro_f1"], m80["macro_f1"])
        self.assertEqual(m80["matched_pairs"], 0)

    def test_parse_yolo_empty_result(self):
        bench = _load_script("scripts/evaluate/benchmark_inference.py")
        self.assertEqual(bench._parse_result_as_rows(SimpleNamespace(boxes=None)), [])


class TestMissingDataScripts(unittest.TestCase):
    def test_build_duplicate_pairs_cli(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            img_dir = td / "imgs"
            img_dir.mkdir()
            for name, color_box in [("a.jpg", True), ("b.jpg", True), ("c.jpg", False)]:
                im = Image.new("RGB", (128, 128), "white")
                draw = ImageDraw.Draw(im)
                if color_box:
                    draw.rectangle([20, 20, 90, 90], fill="black")
                else:
                    draw.ellipse([10, 80, 120, 125], fill="gray")
                im.save(img_dir / name)
            out = td / "dup.json"
            proc = subprocess.run([
                sys.executable, str(ROOT / "scripts/prepare/build_duplicate_pairs.py"),
                "--image-dirs", str(img_dir), "--output", str(out),
            ], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(out.read_text())
            self.assertIn("strong_pairs", data)
            pairs = data["strong_pairs"]
            self.assertGreaterEqual(len(pairs), 1)
            names = [{Path(p["a"]).name, Path(p["b"]).name} for p in pairs]
            self.assertIn({"a.jpg", "b.jpg"}, names)

    def test_export_ground_truth_cli(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            proc_dir = td / "processed"
            proc_dir.mkdir()
            (proc_dir / "stats.json").write_text(json.dumps({"test": {"root_dir": str(td)}}))
            (proc_dir / "pairs_test.jsonl").write_text(json.dumps({
                "image_id": "test/x.jpg", "file_name": "test/images/x.jpg", "split": "test",
                "person_box": [0, 0, 100, 200], "gear_box": [10, 10, 40, 50],
                "gear_class": "helmet", "relation": "wear_helmet",
            }) + "\n")
            out = td / "gt.json"
            proc = subprocess.run([
                sys.executable, str(ROOT / "scripts/prepare/export_ground_truth.py"),
                "--processed-dir", str(proc_dir), "--split", "test", "--output", str(out),
            ], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(out.read_text())
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0][0]["relation"], "wear_helmet")
            self.assertEqual(data[0][0]["group"], "head")

    def test_demo_writes_offline_html_report(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "demo_out"
            proc = subprocess.run([
                sys.executable, str(ROOT / "examples/demo.py"), "--output-dir", str(out),
            ], cwd=td, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((out / "report.html").exists())
            self.assertIn("SYNTHETIC", (out / "report.html").read_text())
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertTrue(metrics["synthetic"])
            self.assertEqual(len(metrics["methods"]), 4)
            self.assertTrue((out / "predictions.json").exists())
            self.assertTrue((out / "figures/pipeline.svg").exists())
            self.assertTrue((out / "figures/metrics.svg").exists())


if __name__ == "__main__":
    unittest.main()
