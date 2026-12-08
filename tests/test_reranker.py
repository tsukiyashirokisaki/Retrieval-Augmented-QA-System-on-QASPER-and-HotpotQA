"""Offline tests for the main-branch reranker and retrieval integration."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from retrieval.pipeline import RetrievalPipeline
from retrieval.reranker import DEFAULT_MODEL, Reranker


def fake_reranker(scores):
    reranker = object.__new__(Reranker)
    reranker.model = Mock()
    reranker.model.predict.side_effect = scores if callable(scores) else None
    if not callable(scores):
        reranker.model.predict.return_value = scores
    return reranker


class RerankerTests(unittest.TestCase):
    def test_main_reranker_orders_original_candidates_without_changing_metadata(self):
        hits = [{"chunk_id": str(i), "text": f"passage {i}", "score": 1 / (i + 1),
                 "rank": i + 1, "doc_id": "paper"} for i in range(3)]
        reranker = fake_reranker([0.1, 0.9, 0.9])
        ranked = reranker.rerank("question", hits, [h["text"] for h in hits], 2)
        self.assertEqual([h["chunk_id"] for h in ranked], ["1", "2"])
        self.assertIs(ranked[0], hits[1])
        self.assertEqual(ranked[0]["rank"], 2)
        self.assertNotIn("retrieval_score", ranked[0])
        reranker.model.predict.assert_called_once_with([("question", h["text"]) for h in hits])

    def test_empty_candidates_do_not_call_model(self):
        reranker = fake_reranker([])
        self.assertEqual(reranker.rerank("q", [], [], 5), [])
        reranker.model.predict.assert_not_called()

    def test_constructor_uses_corrected_model_name_and_main_context_length(self):
        cross_encoder = Mock()
        with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(CrossEncoder=cross_encoder)}):
            Reranker(device="cpu")
        cross_encoder.assert_called_once_with(DEFAULT_MODEL, device="cpu", max_length=512)

    def test_hybrid_candidates_are_scored_before_top_k(self):
        chunks = [{"chunk_id": str(i), "text": f"passage {i}",
                   "document_id": "paper", "doc_id": "paper"} for i in range(4)]
        hits = [{**c, "score": 1.0, "rank": i + 1} for i, c in enumerate(chunks)]
        reranker = fake_reranker([0, 0, 0, 10])
        pipeline = RetrievalPipeline(chunks)
        pipeline.reranker = reranker
        pipeline.bm25 = Mock()
        pipeline.bm25.search.return_value = hits
        dense = Mock()
        dense.search.return_value = hits
        with patch.object(pipeline, "_get_dense", return_value=dense):
            ranked = pipeline.search("q", top_k=1, candidate_k=4,
                                     method="reranked", document_id="paper")
        self.assertEqual(ranked[0]["chunk_id"], "3")
        pipeline.bm25.search.assert_called_once_with("q", 4, "paper")
        dense.search.assert_called_once_with("q", 4, "paper")
        reranker.model.predict.assert_called_once()

    def test_pipeline_falls_back_to_stored_chunk_text(self):
        pipeline = RetrievalPipeline([{"chunk_id": "a", "text": "source text"}])
        pipeline.reranker = fake_reranker([1])
        candidate = {"chunk_id": "a", "score": 1, "rank": 1}
        with patch.object(pipeline, "_retrieve", return_value=[candidate]):
            self.assertEqual(pipeline.search("q", rerank=True), [candidate])
        pipeline.reranker.model.predict.assert_called_once_with([("q", "source text")])

    def test_evaluation_runner_records_reranked_quality_and_settings(self):
        import run_retrieval
        chunks = [{"chunk_id": "a", "text": "alpha", "doc_id": "paper"},
                  {"chunk_id": "b", "text": "beta", "doc_id": "paper"}]
        data = {"chunks": chunks,
                "questions": [{"question_id": "q", "question": "alpha", "doc_id": "paper"}],
                "evidence": [{"question_id": "q", "matched_chunk_ids": ["b"]}]}

        def make_pipeline(*args, **kwargs):
            pipeline = RetrievalPipeline(*args, **kwargs, embed_fn=lambda texts: [[1, 0] for _ in texts])
            pipeline.reranker = fake_reranker(lambda pairs: [int(text == "beta") for _, text in pairs])
            return pipeline

        with tempfile.TemporaryDirectory() as folder:
            argv = ["run_retrieval.py", "--method", "reranked", "--top-k", "1",
                    "--candidate-k", "2", "--output-dir", folder]
            with patch("sys.argv", argv), patch.object(run_retrieval, "load_processed_split", return_value=data), patch.object(
                run_retrieval, "RetrievalPipeline", side_effect=make_pipeline
            ), contextlib.redirect_stdout(io.StringIO()):
                run_retrieval.main()
            summary = json.loads((Path(folder) / "qasper/validation/summary.json").read_text())
            self.assertEqual(set(summary["methods"]), {"reranked"})
            self.assertEqual(summary["methods"]["reranked"]["metrics"]["recall@k"], 1)
            self.assertIn("reranker_setup_seconds", summary)
            self.assertEqual(summary["reranker"]["reranker_model"], DEFAULT_MODEL)


if __name__ == "__main__":
    unittest.main()
