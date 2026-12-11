import unittest

import pandas as pd

from halden_router import DESKS
from halden_router.core import (
    audit_data,
    count_cross_split_prefix_groups,
    count_cross_split_prefix_matches,
    parse_desk,
    score_predictions,
    stratified_split,
)


class RoutingCoreTests(unittest.TestCase):
    def test_parser_accepts_only_one_exact_desk_label(self):
        self.assertEqual(parse_desk("Cards"), "Cards")
        self.assertEqual(parse_desk("Desk: cards"), "Cards")
        self.assertIsNone(parse_desk("Cards because the complaint concerns a card"))

    def test_invalid_predictions_count_as_misroutes(self):
        scores = score_predictions(pd.Series(["Cards", "Mortgage"]), ["Cards", None])
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertEqual(scores["misroutes_per_1000"], 500.0)

    def test_audit_reports_rows_in_duplicate_prefix_groups_and_baseline(self):
        data = pd.DataFrame(
            {
                "desk": ["Cards", "Cards", "Mortgage"],
                "narrative": ["A" * 60 + "one", "A" * 60 + "two", "B" * 60],
            }
        )
        result = audit_data(data)
        self.assertEqual(result["narratives_in_repeated_first_60_groups"], 2)
        self.assertEqual(result["repeated_first_60_prefix_pairs"], 1)
        self.assertAlmostEqual(result["majority_baseline_accuracy"], 2 / 3)

    def test_split_is_deterministic_and_preserves_every_row(self):
        data = pd.DataFrame(
            {
                "desk": [desk for desk in DESKS for _ in range(10)],
                "narrative": [f"complaint {index}" for index in range(len(DESKS) * 10)],
            }
        )
        train_a, test_a = stratified_split(data, 42)
        train_b, test_b = stratified_split(data, 42)
        self.assertEqual(train_a["narrative"].tolist(), train_b["narrative"].tolist())
        self.assertEqual(test_a["narrative"].tolist(), test_b["narrative"].tolist())
        self.assertEqual(len(train_a) + len(test_a), len(data))

    def test_cross_split_prefix_count_counts_heldout_rows_matching_training(self):
        train = pd.DataFrame({"narrative": ["A" * 60 + "train", "B" * 60 + "train"]})
        heldout = pd.DataFrame(
            {"narrative": ["A" * 60 + "test-1", "A" * 60 + "test-2", "C" * 60]}
        )
        self.assertEqual(count_cross_split_prefix_matches(train, heldout), 2)
        self.assertEqual(count_cross_split_prefix_groups(train, heldout), 1)


if __name__ == "__main__":
    unittest.main()
