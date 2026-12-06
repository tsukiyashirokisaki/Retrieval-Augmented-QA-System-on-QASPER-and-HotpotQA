import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.qasper_tables import main


class TableTests(unittest.TestCase):
    def test_completed_results_and_incomplete_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(embedding_model="embed", dense_backend="pgvector", vector_search="exact",
                          top_k=5, candidate_k=20, chunks_sha256="chunks", retrieval_code_sha256="code",
                          reranker={"reranker_model": "cross-encoder"})
            retrieval = {**common, "question_ids": ["q"], "questions_sha256": "questions",
                         "questions": 1, "seed": 42}
            result = {"metrics": {"recall@k": .5, "precision@k": .2, "mrr@k": .25},
                      "latency": {"mean_seconds": .1}, "evaluated_questions": 1}
            def write(path, data):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
            for stage, methods in (("retrieval", ["bm25", "dense", "hybrid"]), ("reranked", ["reranked"])):
                write(root / f"retrieval_{stage}/qasper/validation/summary.json",
                      {**retrieval, "methods": {m: result for m in methods}})
            scores = {"Answer F1": .25, "Evidence F1": .4,
                      "Answer F1 by type": dict(extractive=.1, abstractive=.2, boolean=.3, none=.4)}
            for method in ("bm25", "dense", "hybrid", "reranked"):
                folder = root / "qa/validation" / method
                write(folder / "manifest.json", {**common, "method": method, "model": "generator", "prompt": "baseline"})
                write(folder / "summary.json", {"completed": True, "predictions": 1, "expected_questions": 1,
                                                "scores": scores, "empty_answers": 0})
            output = root / "tables.md"
            with patch("sys.argv", ["tables", str(root), "--output", str(output)]):
                main()
                text = output.read_text(encoding="utf-8")
                self.assertIn("| reranked | 50.00 | 20.00 | 25.00 | 100.00 | 1 |", text)
                self.assertIn("| hybrid | 25.00 | 40.00", text)
                summary = root / "qa/validation/hybrid/summary.json"
                data = json.loads(summary.read_text(encoding="utf-8"))
                data["completed"] = False
                write(summary, data)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    main()


if __name__ == "__main__":
    unittest.main()
