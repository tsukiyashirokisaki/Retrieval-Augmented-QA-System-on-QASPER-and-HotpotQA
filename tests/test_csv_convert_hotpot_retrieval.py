import csv
import json
from pathlib import Path
import tempfile
import unittest

from csv_convert_hotpot_retrieval import process_folder


class HotpotCsvTests(unittest.TestCase):
    def test_nested_results_and_questions_without_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "retrieval_bm25_rerankFalse_hops1_1k"
            nested = run / "hotpot" / "validation"
            nested.mkdir(parents=True)
            output = root / "csv"
            output.mkdir()
            records = [
                {"question_id": "q1", "question": "Question?", "method": "bm25", "latency_seconds": 0.1,
                 "metrics": {"recall@k": 0.5, "precision@k": 0.2, "mrr@k": 1.0},
                 "relevant_chunk_ids": ["a"], "hits": [{"rank": 1, "chunk_id": "a", "text": "Evidence"}]},
                {"question_id": "q2", "question": "No hits?", "method": "bm25", "hits": []},
            ]
            (nested / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            process_folder(run, output)
            with (output / f"{run.name}.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["question_id"] for row in rows], ["q1", "q2"])
            self.assertEqual(rows[0]["recall@k"], "0.5")
            self.assertEqual(rows[0]["text"], "Evidence")
            self.assertEqual(rows[1]["chunk_id"], "")


if __name__ == "__main__":
    unittest.main()
