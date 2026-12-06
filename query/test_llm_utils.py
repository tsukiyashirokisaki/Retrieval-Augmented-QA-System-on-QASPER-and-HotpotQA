import contextlib
import io
import json
import unittest

from query.llm_utils import get_qasper_prediction


class QasperPredictionTests(unittest.TestCase):
    def parse(self, obj, chunks=("first", "second", "third")):
        with contextlib.redirect_stdout(io.StringIO()):
            return get_qasper_prediction("q", json.dumps(obj), chunks)

    def test_numeric_strings_are_resolved_as_indices(self):
        row = self.parse({"predicted_answer": "No", "predicted_evidence": ["0", "2"]})
        self.assertEqual(row["predicted_answer"], "No")
        self.assertEqual(row["predicted_evidence"], ["first", "third"])
        self.assertFalse(row["evidence_parse_error"])

    def test_invalid_indices_do_not_discard_answer_or_valid_selections(self):
        row = self.parse({"predicted_answer": "Yes", "predicted_evidence": [1, "Abstract", -1, 9, True]})
        self.assertEqual(row["predicted_answer"], "Yes")
        self.assertEqual(row["predicted_evidence"], ["second"])
        self.assertTrue(row["evidence_parse_error"])

    def test_missing_evidence_does_not_erase_answer(self):
        row = self.parse({"predicted_answer": "Yes"})
        self.assertEqual(row["predicted_answer"], "Yes")
        self.assertEqual(row["predicted_evidence"], [])
        self.assertTrue(row["evidence_parse_error"])

    def test_empty_evidence_is_valid(self):
        row = self.parse({"predicted_answer": "Unanswerable", "predicted_evidence": []})
        self.assertFalse(row["evidence_parse_error"])

    def test_invalid_json_is_not_guessed(self):
        with contextlib.redirect_stdout(io.StringIO()):
            row = get_qasper_prediction("q", r'{"predicted_answer":"\prime","predicted_evidence":[0]}', ["text"])
        self.assertEqual(row["predicted_answer"], "")
        self.assertTrue(row["evidence_parse_error"])


if __name__ == "__main__":
    unittest.main()
