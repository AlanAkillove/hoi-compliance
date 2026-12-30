import unittest
import numpy as np

from hoi_compliance.fusion.selective import (
    apply_selective_predictions, select_for_visual_verification, selection_summary,
)


class TestSelectiveInference(unittest.TestCase):
    def test_threshold_is_strict_and_fraction(self):
        conf = np.asarray([0.2, 0.599, 0.6, 0.9])
        mask = select_for_visual_verification(conf, threshold=0.6)
        np.testing.assert_array_equal(mask, [True, True, False, False])
        s = selection_summary(mask)
        self.assertEqual(s["total_candidates"], 4)
        self.assertEqual(s["selected_calls"], 2)
        self.assertAlmostEqual(s["call_fraction"], 0.5)
        self.assertAlmostEqual(s["saved_fraction"], 0.5)

    def test_empty_summary(self):
        s = selection_summary(np.zeros(0, dtype=bool))
        self.assertEqual(s["call_fraction"], 0.0)

    def test_apply_selective_predictions(self):
        direct_rel = np.asarray([0, 1, 2, 3], dtype=np.int8)
        direct_conf = np.asarray([0.9, 0.3, 0.8, 0.4], dtype=np.float32)
        fused_rel = np.asarray([3, 1, 1, 2], dtype=np.int8)
        fused_scores = np.asarray([0.1, 0.42, 0.2, 0.37], dtype=np.float32)
        mask = select_for_visual_verification(direct_conf, 0.6)
        rel, scores = apply_selective_predictions(
            direct_rel, direct_conf, fused_rel, fused_scores, mask
        )
        np.testing.assert_array_equal(rel, [0, 1, 2, 2])
        np.testing.assert_allclose(scores, [0.9, 0.42, 0.8, 0.37], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
