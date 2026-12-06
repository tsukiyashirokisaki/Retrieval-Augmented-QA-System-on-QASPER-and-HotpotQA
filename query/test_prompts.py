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
        prompt = get_hotpot_prompt(data)
        self.assertIn("Article: A\n[0] First.\n[1] Second.", prompt)
        self.assertIn("Article: B\n[0] Other.", prompt)

    def test_runner_uses_selected_model_and_evidence_length(self):
        from run_e2equery import query_qasper, query_hotpot
        args = SimpleNamespace(split="validation", model="selected-model", top_k=5,
                               candidate_k=20, method="bm25", evidence_max_len=6,
                               standardize_answers=True)
        data = {"id": "paper", "title": "Title", "abstract": "Abstract",
                "qas": {"question_id": ["q"], "question": ["Q?"]}}
        pipeline = Mock()
        pipeline.search.return_value = [{"text": "A long passage"}]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "predictions.jsonl"
            with patch("run_e2equery.load_dataset", return_value=[data]), patch(
                "run_e2equery.chat", return_value='{"predicted_answer":"Yes","predicted_evidence":[0]}'
            ) as chat, contextlib.redirect_stderr(io.StringIO()):
                query_qasper(args, pipeline, str(output))
            self.assertEqual(chat.call_args.kwargs["model"], "selected-model")
            self.assertIn("0. A long\n", chat.call_args.args[0])
            row = json.loads(output.read_text())
            self.assertEqual(row["predicted_evidence"], ["A long passage"])
            hotpot = {"id": "h", "question": "Q?", "context": {"title": ["A"], "sentences": [["Text."]]}}
            with patch("run_e2equery.load_dataset", return_value=[hotpot]), patch(
                "run_e2equery.chat", return_value='{"answer":"Yes","supporting_facts":[["A",0]]}'
            ) as chat:
                query_hotpot(args, pipeline, str(Path(tmp) / "hotpot.json"))
            self.assertEqual(chat.call_args.kwargs["model"], "selected-model")


if __name__ == "__main__":
    unittest.main()
