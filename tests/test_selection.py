import unittest
import numpy as np

from hoi_compliance.selection.target_selection import (
    compute_image_selection_features, select_equal_box_prefix,
    select_greedy_diversity, select_k_center, select_random, select_topk,
    selection_cost_summary,
)


class TestSelection(unittest.TestCase):
    def test_uncertainty_anomaly_disagreement(self):
        dets = [
            {"class_name": "person", "box": [0, 0, 100, 200], "confidence": 0.9},
            {"class_name": "helmet", "box": [10, 10, 40, 40], "confidence": 0.8},
            {"class_name": "vest", "box": [10, 80, 50, 140], "confidence": 0.7},
        ]
        f = compute_image_selection_features(dets, probe_pos_probabilities=[(0.9, True), (0.2, True)])
        self.assertAlmostEqual(f["uncertainty"], 0.25, places=4)  # mean(1-0.8, 1-0.7)
        self.assertAlmostEqual(f["relation_anomaly"], 0.0)
        self.assertAlmostEqual(f["disagreement"], 0.45, places=4)

    def test_missing_and_conflict(self):
        no_person = [{"class_name": "helmet", "box": [0, 0, 10, 10], "confidence": 0.9}]
        f = compute_image_selection_features(no_person)
        self.assertEqual(f["uncertainty"], 1.0)
        self.assertEqual(f["relation_anomaly"], 1.0)
        conflict = [
            {"class_name": "person", "box": [0, 0, 100, 200], "confidence": 0.9},
            {"class_name": "helmet", "box": [10, 10, 40, 40], "confidence": 0.8},
            {"class_name": "no_helmet", "box": [10, 10, 40, 40], "confidence": 0.7},
            {"class_name": "vest", "box": [10, 80, 50, 140], "confidence": 0.6},
        ]
        f2 = compute_image_selection_features(conflict)
        self.assertGreater(f2["relation_anomaly"], 0.0)
        self.assertAlmostEqual(f2["uncertainty"], (0.2 + 0.4) / 2)

    def test_random_topk_and_kcenter(self):
        a = select_random(20, 5, seed=0)
        b = select_random(20, 5, seed=0)
        c = select_random(20, 5, seed=1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(select_topk([0.1, 0.9, 0.5, 0.8], 2), [1, 3])
        emb = np.asarray([[1.0, 0.0], [0.99, 0.01], [-1.0, 0.0], [-0.99, -0.01]], dtype=np.float32)
        chosen = select_k_center(emb, 2)
        self.assertEqual(len(set(chosen)), 2)
        self.assertTrue(any(i in (0, 1) for i in chosen) and any(i in (2, 3) for i in chosen))

    def test_greedy_diversity_and_equal_box(self):
        emb = np.asarray([[1.0, 0.0], [0.99, 0.01], [-1.0, 0.0], [-0.99, -0.01]], dtype=np.float32)
        chosen = select_greedy_diversity([0.0, 0.0, 0.0, 0.0], emb, 2)
        self.assertEqual(len(set(chosen)), 2)
        self.assertTrue(any(i in (0, 1) for i in chosen) and any(i in (2, 3) for i in chosen))
        prefix = select_equal_box_prefix([0, 1, 2, 3], [5, 6, 10, 2], 12)
        self.assertEqual(prefix, [0, 1])
        cost = selection_cost_summary(prefix, {"boxes": [5, 6, 10, 2], "pairs": [1, 2, 3, 4]})
        self.assertEqual(cost, {"boxes": 11, "pairs": 3})


if __name__ == "__main__":
    unittest.main()
