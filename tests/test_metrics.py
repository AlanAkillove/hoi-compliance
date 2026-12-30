import unittest

from hoi_compliance.evaluation.relation_metrics import (
    bootstrap_relation_metrics, evaluate_relation_predictions,
)


def gt_pair(rel, group):
    return {"person_box": [0, 0, 100, 200], "gear_box": [20, 20, 60, 60], "relation": rel, "group": group}


def pred_pair(rel, group, score=0.9, box_offset=0.0):
    return {
        "person_box": [0, 0, 100, 200], "group": group,
        "gear_box": [20 + box_offset, 20, 60 + box_offset, 60],
        "relation": rel, "score": score,
    }


class TestRelationMetrics(unittest.TestCase):
    def test_perfect_macro_and_micro(self):
        gts = [[gt_pair("wear_helmet", "head"), gt_pair("wear_vest", "torso")]]
        preds = [[pred_pair("wear_helmet", "head"), pred_pair("wear_vest", "torso")]]
        m = evaluate_relation_predictions(preds, gts, threshold=0.25)
        self.assertAlmostEqual(m["matched_relation_accuracy"], 1.0)
        self.assertEqual(m["per_class"]["wear_helmet"]["tp"], 1)
        self.assertEqual(m["per_class"]["not_wear_helmet"]["f1"], 0.0)

    def test_wrong_state_and_threshold(self):
        gts = [[gt_pair("wear_helmet", "head")]]
        preds = [[pred_pair("not_wear_helmet", "head", score=0.9)]]
        m = evaluate_relation_predictions(preds, gts, threshold=0.25)
        self.assertEqual(m["matched_relation_accuracy"], 0.0)
        self.assertEqual(m["per_class"]["not_wear_helmet"]["fp"], 1)
        self.assertEqual(m["per_class"]["wear_helmet"]["fn"], 1)
        # below threshold prediction is ignored
        preds_low = [[pred_pair("wear_helmet", "head", score=0.1)]]
        m_low = evaluate_relation_predictions(preds_low, gts, threshold=0.25)
        self.assertEqual(m_low["matched_pairs"], 0)
        self.assertEqual(m_low["per_class"]["wear_helmet"]["fn"], 1)
        self.assertEqual(m_low["per_class"]["wear_helmet"]["fp"], 0)

    def test_duplicate_high_score_prediction_is_fp(self):
        gts = [[gt_pair("wear_helmet", "head")]]
        preds = [[pred_pair("wear_helmet", "head", score=0.9), pred_pair("wear_helmet", "head", score=0.8)]]
        m = evaluate_relation_predictions(preds, gts, threshold=0.25)
        self.assertEqual(m["per_class"]["wear_helmet"]["tp"], 1)
        self.assertEqual(m["per_class"]["wear_helmet"]["fp"], 1)
        self.assertEqual(m["matched_pairs"], 1)

    def test_empty_predictions_and_cross_group(self):
        gts = [[gt_pair("wear_helmet", "head")]]
        m_empty = evaluate_relation_predictions([[]], gts, threshold=0.25)
        self.assertEqual(m_empty["macro_f1"], 0.0)
        # a torso prediction must not match a head GT pair
        m_cross = evaluate_relation_predictions([[pred_pair("wear_helmet", "torso")]], gts, threshold=0.25)
        self.assertEqual(m_cross["matched_pairs"], 0)
        self.assertEqual(m_cross["per_class"]["wear_helmet"]["fp"], 1)
        self.assertEqual(m_cross["per_class"]["wear_helmet"]["fn"], 1)

    def test_bootstrap_runs(self):
        gts = [[gt_pair("wear_helmet", "head"), gt_pair("wear_vest", "torso")]] * 4
        preds = [[pred_pair("wear_helmet", "head"), pred_pair("wear_vest", "torso")]] * 4
        ci = bootstrap_relation_metrics(preds, gts, threshold=0.25, n_boot=50, seed=1)
        self.assertAlmostEqual(ci["macro_f1"]["point"], 0.5)
        self.assertEqual(len(ci["macro_f1"]["ci95"]), 2)


if __name__ == "__main__":
    unittest.main()
