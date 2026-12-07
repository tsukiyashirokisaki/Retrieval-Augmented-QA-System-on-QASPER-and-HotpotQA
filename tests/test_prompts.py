"""Offline checks for shared prompt construction and runner integration."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from query.pipeline import get_qasper_prompts
from query.prompts import get_hotpot_prompt, get_qasper_prompt


class PromptTests(unittest.TestCase):
    def test_qasper_full_chunk_is_default_and_limit_is_optional(self):
        data = {"id": "paper", "title": "Title", "abstract": "Abstract",
                "qas": {"question": ["Where is the evidence?"]}}
        passage = "A" * 300 + " evidence at the end"
        pipeline = Mock()
        pipeline.search.return_value = [{"text": passage}]
        args = SimpleNamespace(top_k=5, candidate_k=20, method="hybrid")
        prompts, evidence = get_qasper_prompts(args, data, pipeline)
        self.assertIn("0. " + passage, prompts[0])
        self.assertEqual(evidence, [[passage]])
        limited = get_qasper_prompt(data, "Q", [passage], evidence_max_len=250)
        self.assertIn("0. " + "A" * 250, limited)
        self.assertNotIn("evidence at the end", limited)

    def test_qasper_retrieval_alignment_and_prompt_modes(self):
        data = {"id": "paper", "title": "Title", "abstract": "Abstract",
                "qas": {"question": ["Is this supported?", "What is supported?"]}}
        pipeline = Mock()
        pipeline.search.return_value = [{"text": "A long passage containing evidence"}]
        args = SimpleNamespace(top_k=5, candidate_k=20, method="hybrid", standardize_answers=True)
        prompts, evidence = get_qasper_prompts(args, data, pipeline, evidence_max_len=6)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(evidence, [["A long passage containing evidence"]] * 2)
        self.assertIn("0. A long", prompts[0])
        self.assertNotIn("containing evidence", prompts[0])
        self.assertIn('exactly "Unanswerable"', prompts[0])
        self.assertIn('exactly "Yes" or "No"', prompts[0])
        pipeline.search.assert_any_call("Is this supported?", top_k=5, method="hybrid",
                                        document_id="paper", candidate_k=20)
        baseline = get_qasper_prompt(data, "Q", [])
        self.assertIn("If the question is unanswerable, say so.", baseline)
        self.assertNotIn('exactly "Unanswerable"', baseline)

    def test_hotpot_original_sentence_coordinates(self):
        data = {"question": "Q", "context": {"title": ["A", "B"],
                "sentences": [["First.", "Second."], ["Other."]]}}
        pipeline = Mock()
        pipeline.search.return_value = [{"title": "A", "text": "Second."},
                                        {"title": "B", "text": "Other."}]
        args = SimpleNamespace(top_k=5, method="hybrid", candidate_k=20)
        prompt, evidence = get_hotpot_prompt(data, pipeline, args, return_evidence_map=True)
        self.assertEqual(evidence, [("A", 1, "Second."), ("B", 0, "Other.")])
        self.assertIn("[Evidence 0] Article: A | Original sentence index: 1", prompt)
        self.assertIn("[Evidence 1] Article: B | Original sentence index: 0", prompt)

    def test_runner_uses_selected_model_and_evidence_length(self):
        from run_e2equery import query_qasper, query_hotpot
        args = SimpleNamespace(split="validation", model="selected-model", top_k=5,
                               candidate_k=20, method="bm25", evidence_max_len=6,
                               standardize_answers=True, limit=None, hops=1)
        data = {"id": "paper", "title": "Title", "abstract": "Abstract",
                "qas": {"question_id": ["q"], "question": ["Q?"]}}
        pipeline = Mock()
        pipeline.search.return_value = [{"text": "A long passage"}]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "predictions.jsonl"
            with patch("run_e2equery.load_limited_dataset", return_value=[data]), patch(
                "run_e2equery.chat", return_value='{"predicted_answer":"Yes","predicted_evidence":[0]}'
            ) as chat, contextlib.redirect_stderr(io.StringIO()):
                query_qasper(args, pipeline, str(output))
            self.assertEqual(chat.call_args.kwargs["model"], "selected-model")
            self.assertIn("0. A long\n", chat.call_args.args[0])
            row = json.loads(output.read_text())
            self.assertEqual(row["predicted_evidence"], ["A long passage"])
            hotpot = {"id": "h", "question": "Q?", "context": {"title": ["A"], "sentences": [["Text."]]}}
            pipeline.search.return_value = [{"title": "A", "text": "Text."}]
            hotpot_output = Path(tmp) / "hotpot.json"
            with patch("run_e2equery.load_processed_split", return_value={"questions": [{"question_id": "h"}]}), patch(
                "run_e2equery.load_limited_dataset", return_value=[hotpot]), patch(
                "run_e2equery.chat", return_value='{"answer":"Yes","evidence_ids":[0]}'
            ) as chat:
                query_hotpot(args, pipeline, str(hotpot_output))
            self.assertEqual(chat.call_args.args[1], "selected-model")
            prediction = json.loads(hotpot_output.read_text())
            self.assertEqual(prediction["answer"]["h"], "Yes")
            self.assertEqual(prediction["sp"]["h"], [["A", 0]])

    def test_hotpot_followup_preserves_earlier_evidence(self):
        data = {"question": "Original?", "context": {"title": ["A", "B"],
                "sentences": [["First."], ["Second."]]}}
        pipeline = Mock()
        pipeline.search.side_effect = [[{"title": "A", "text": "First."}],
                                       [{"title": "B", "text": "Second."}]]
        args = SimpleNamespace(top_k=5, method="hybrid", candidate_k=20)
        _, first = get_hotpot_prompt(data, pipeline, args, return_evidence_map=True)
        prompt, second = get_hotpot_prompt(data, pipeline, args, return_evidence_map=True,
                                           retrieval_query="Followup?", prior_evidence=first)
        self.assertEqual(second, [("A", 0, "First."), ("B", 0, "Second.")])
        self.assertIn("First.", prompt)
        self.assertIn("Second.", prompt)
        self.assertEqual(pipeline.search.call_args.args[0], "Followup?")

    def test_runner_accepts_hotpot_and_qasper_options_together(self):
        from run_e2equery import parse_args
        argv = ["run_e2equery.py", "--dataset", "hotpot", "--split", "validation",
                "--limit", "100", "--hops", "2", "--rerank", "--evidence-max-len", "250"]
        with patch("sys.argv", argv):
            args = parse_args()
        self.assertEqual((args.limit, args.hops, args.evidence_max_len), (100, 2, 250))
        self.assertTrue(args.rerank)
        self.assertEqual(args.reranker_model, "cross-encoder/ms-marco-MiniLM-L6-v2")


if __name__ == "__main__":
    unittest.main()
