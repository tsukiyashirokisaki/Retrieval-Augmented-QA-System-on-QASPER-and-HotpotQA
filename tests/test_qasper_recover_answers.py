import unittest

from scripts.qasper_recover_answers import full_split_scores_match


class RecoveryScoreCompatibilityTests(unittest.TestCase):
    def test_accepts_added_count_for_the_same_full_split(self):
        saved = {"Answer F1": 0.5, "Evidence F1": 0.25, "Missing predictions": 0}
        self.assertTrue(full_split_scores_match({**saved, "Evaluated questions": 2}, saved, 2))
        self.assertTrue(full_split_scores_match(saved, {**saved, "Evaluated questions": 2}, 2))

    def test_rejects_different_scores_or_subset_counts(self):
        saved = {"Answer F1": 0.5, "Evidence F1": 0.25, "Missing predictions": 0}
        self.assertFalse(full_split_scores_match({**saved, "Answer F1": 0.6}, saved, 2))
        self.assertFalse(full_split_scores_match({**saved, "Evaluated questions": 1}, saved, 2))
        self.assertFalse(full_split_scores_match(saved, {**saved, "Evaluated questions": 1}, 2))


if __name__ == "__main__":
    unittest.main()
