import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from hoi_compliance.datasets.construction import (
    build_relation_pairs, export_yolo_dataset, find_near_duplicate_groups,
    load_pair_ground_truth, load_yolo_dataset,
)
from hoi_compliance.datasets.schema import (
    assign_person, box_area, box_center_inside, iou, relation_group, xywh_to_xyxy,
)


class TestGeometryAndSchema(unittest.TestCase):
    def test_box_conversion_and_iou(self):
        self.assertEqual(xywh_to_xyxy([10, 20, 30, 40]), [10.0, 20.0, 40.0, 60.0])
        self.assertAlmostEqual(box_area([0, 0, 10, 5]), 50.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_center_inside_and_association(self):
        person = [0, 0, 100, 200]
        self.assertTrue(box_center_inside([40, 20, 60, 50], person))
        self.assertFalse(box_center_inside([120, 20, 140, 50], person))
        # both contain the center; equal overlap keeps the first person
        self.assertEqual(assign_person([40, 20, 60, 50], [person, [30, 10, 80, 70]]), 0)
        # overlap >= 0.3 accepted when center outside; below 0.3 rejected
        self.assertEqual(assign_person([80, 20, 140, 50], [person]), 0)
        self.assertIsNone(assign_person([95, 20, 200, 50], [person]))
        self.assertIsNone(assign_person([10, 10, 20, 20], []))

    def test_relation_group(self):
        self.assertEqual(relation_group("helmet"), "head")
        self.assertEqual(relation_group("not_wear_helmet"), "head")
        self.assertEqual(relation_group("vest"), "torso")
        self.assertEqual(relation_group("not_wear_vest"), "torso")


class TestRelationPairConstruction(unittest.TestCase):
    def test_build_pairs_and_reject_unattached(self):
        split_data = {
            "images": [{"id": 1, "file_name": "img.jpg", "width": 200, "height": 200}],
            "annotations": [
                {"id": 0, "image_id": 1, "category_id": "person", "bbox": [10, 10, 80, 160]},
                {"id": 1, "image_id": 1, "category_id": "helmet", "bbox": [30, 15, 30, 30]},
                {"id": 2, "image_id": 1, "category_id": "no_vest", "bbox": [25, 100, 40, 50]},
                {"id": 3, "image_id": 1, "category_id": "vest", "bbox": [150, 150, 20, 20]},
            ],
            "categories": [],
        }
        pairs, stats = build_relation_pairs(split_data, "test")
        self.assertEqual(len(pairs), 2)
        rels = {p["relation"] for p in pairs}
        self.assertEqual(rels, {"wear_helmet", "not_wear_vest"})
        self.assertEqual(stats["pairs"], 2)
        self.assertEqual(stats["unattached_vest"], 1)
        self.assertEqual(stats["persons"], 1)

    def test_yolo_loader_maps_and_exports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "raw"
            for sp in ["train", "test"]:
                (root / sp / "images").mkdir(parents=True)
                (root / sp / "labels").mkdir(parents=True)
                Image.new("RGB", (100, 100), "white").save(root / sp / "images" / f"{sp}_1.jpg")
                (root / sp / "labels" / f"{sp}_1.txt").write_text(
                    "0 0.5 0.5 0.4 0.8\n1 0.5 0.2 0.2 0.2\n3 0.5 0.6 0.2 0.3\n", encoding="utf-8"
                )
            splits = load_yolo_dataset(root, class_names=["person", "helmet", "vest", "no_vest"], splits=("train", "test"))
            self.assertEqual(len(splits["train"]["images"]), 1)
            self.assertEqual(len(splits["train"]["annotations"]), 3)

            processed = Path(td) / "processed"
            processed.mkdir()
            data = dict(splits["train"])
            data.pop("root_dir")
            (processed / "instances_train.json").write_text(json.dumps(data))
            (processed / "stats.json").write_text(json.dumps({
                "train": {"root_dir": str(root), "pairs": 1, "images": 1}
            }))
            (processed / "pairs_train.jsonl").write_text(json.dumps({
                "image_id": "train/train_1.jpg", "file_name": "train/images/train_1.jpg",
                "split": "train", "person_box": [30, 10, 70, 90], "gear_box": [40, 10, 60, 30],
                "gear_class": "helmet", "relation": "wear_helmet",
            }) + "\n")
            yaml_path = export_yolo_dataset(processed, "five_class", Path(td) / "yolo", copy_images=True)
            self.assertTrue(yaml_path.exists())
            self.assertIn("no_helmet", yaml_path.read_text())
            label_file = Path(td) / "yolo/train/labels/train_1.txt"
            self.assertTrue(label_file.exists())
            self.assertEqual(len(label_file.read_text().strip().splitlines()), 3)
            paths, gt = load_pair_ground_truth(processed, "train")
            self.assertEqual(len(paths), 1)
            self.assertEqual(gt[0][0]["relation"], "wear_helmet")


class TestDuplicateGrouping(unittest.TestCase):
    def test_group_isolation(self):
        names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        groups = find_near_duplicate_groups(names, [{"a": "dir/a.jpg", "b": "dir/b.jpg"}])
        self.assertEqual(groups["a.jpg"], groups["b.jpg"])
        self.assertNotEqual(groups["a.jpg"], groups["c.jpg"])


if __name__ == "__main__":
    unittest.main()
