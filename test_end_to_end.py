"""Offline checks: python -m unittest test_end_to_end"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from end_to_end import build_prompt, generate, load_qasper_gold, score_qasper


class EndToEndTests(unittest.TestCase):
    def test_prompt_contains_no_gold_and_preserves_paragraph_evidence(self):
        hits = [{"text": "Retrieved window", "source_paragraphs": [
            {"paragraph_text": "Original paragraph"}]}]
        prompt, _ = build_prompt("Question?", hits, {"Original paragraph": "Original  paragraph"})
        self.assertIn("Retrieved window", prompt)
        self.assertNotIn("Original  paragraph", prompt)
        pred, _, error = generate("Question?", hits, {"Original paragraph": "Original  paragraph"},
            "mock", 100, chat_fn=lambda *a, **k: '{"predicted_answer":"Yes","evidence_ids":["p0"]}')
        self.assertIsNone(error)
        self.assertEqual(pred["evidence"], ["Original  paragraph"])

    def test_invalid_citation_is_a_failed_prediction(self):
        pred, _, error = generate("Q", [], {}, "mock", 100,
            chat_fn=lambda *a, **k: '{"predicted_answer":"Yes","evidence_ids":["invented"]}')
        self.assertIsNotNone(error)
        self.assertEqual(pred["answer"], "")

    def test_reference_maxima_are_independent_and_unanswerable_is_scored(self):
        gold = {"q": [{"answer": "Saturn", "evidence": ["A"], "type": "extractive"},
                      {"answer": "Jupiter", "evidence": ["B"], "type": "extractive"}],
                "u": [{"answer": "Unanswerable", "evidence": [], "type": "none"}]}
        result = score_qasper(gold, {"q": {"answer": "Saturn", "evidence": ["B"]},
                                    "u": {"answer": "Unanswerable", "evidence": []}})
        self.assertEqual(result["Answer F1"], 1)
        self.assertEqual(result["Evidence F1"], 1)

    def test_full_runner_with_mock_generation(self):
        # Use workspace scratch space to avoid Windows temp-directory restrictions.
        scratch = Path("artifacts")
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            folder = root / "qasper" / "dev"
            folder.mkdir(parents=True)
            qas = [{"question_id": "q", "question": "What has rings?", "answers": [{"answer": {
                "unanswerable": False, "extractive_spans": ["Saturn"], "evidence": ["Saturn has rings."]}}]}]
            raw = {"paper": {"full_text": [{"paragraphs": ["Saturn has rings."]}], "qas": qas}}
            gold_path = root / "gold.json"
            gold_path.write_text(json.dumps(raw), encoding="utf-8")
            gold, _ = load_qasper_gold(gold_path)
            self.assertEqual(gold["q"][0]["answer"], "Saturn")
            for name, rows in {
                "chunks": [{"chunk_id": "c", "doc_id": "paper", "text": "Saturn has rings.",
                            "source_paragraphs": [{"paragraph_text": "Saturn has rings."}]}],
                "questions": [{"question_id": "q", "question": "What has rings?", "doc_id": "paper"}],
                "evidence_chunk_map": [{"question_id": "q", "matched_chunk_ids": ["c"]}],
            }.items():
                (folder / f"{name}_qasper.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (folder / "preprocessing_report_qasper.json").write_text("{}")
            from run_retrieval import main
            argv = ["run_retrieval.py", "--end-to-end", "--gold", str(gold_path),
                    "--processed-dir", str(root), "--output-dir", str(root / "out"), "--top-k", "1"]
            # main configures stdout; StringIO intentionally has no reconfigure method.
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), patch(
                "query.llm_utils.chat", return_value='{"predicted_answer":"Saturn","evidence_ids":["p0"]}'
            ) as chat:
                main()
            self.assertEqual(chat.call_count, 2)  # one warmup and one measured query
            summary = json.loads((root / "out/qasper/dev/summary.json").read_text())
            method = summary["methods"]["bm25"]
            self.assertEqual(method["answer_quality"]["Answer F1"], 1)
            self.assertEqual(method["answer_quality"]["Evidence F1"], 1)
            self.assertEqual(method["latency"]["end_to_end"]["count"], 1)
            self.assertEqual(method["metrics"]["recall@k"], 1)


if __name__ == "__main__":
    unittest.main()
