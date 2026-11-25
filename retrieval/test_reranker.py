"""Offline reranking tests: no model downloads or Ollama required."""
import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch

from retrieval.pipeline import RetrievalPipeline
from retrieval.reranker import CrossEncoderReranker


class RerankerTests(unittest.TestCase):
    def test_scoring_preserves_sources_and_does_not_mutate_candidates(self):
        hits = [{"chunk_id": str(i), "text": f"passage {i}", "score": 1 / (i + 1),
                 "rank": i + 1, "doc_id": "paper"} for i in range(3)]
        scorer = Mock(return_value=[0.1, 0.9, 0.9])
        ranked = CrossEncoderReranker(score_fn=scorer).rerank("question", hits, 2)
        self.assertEqual([h["chunk_id"] for h in ranked], ["1", "2"])
        self.assertEqual([h["rank"] for h in ranked], [1, 2])
        self.assertEqual(ranked[0]["retrieval_rank"], 2)
        self.assertEqual(ranked[0]["doc_id"], "paper")
        self.assertEqual(hits[1]["score"], 0.5)
        scorer.assert_called_once_with([("question", h["text"]) for h in hits])

    def test_empty_and_invalid_scores(self):
        scorer = Mock(return_value=[float("nan")])
        reranker = CrossEncoderReranker(score_fn=scorer)
        self.assertEqual(reranker.rerank("q", []), [])
        scorer.assert_not_called()
        with self.assertRaises(ValueError):
            reranker.rerank("q", [{"text": "p", "score": 1, "rank": 1}])
        scorer.return_value = []
        with self.assertRaises(ValueError):
            reranker.rerank("q", [{"text": "p", "score": 1, "rank": 1}])

    def test_hybrid_candidates_are_filtered_and_scored_before_top_k(self):
        chunks = [{"chunk_id": str(i), "text": f"passage {i}",
                   "document_id": "paper", "doc_id": "paper"} for i in range(4)]
        hits = [{**c, "score": 1.0, "rank": i + 1} for i, c in enumerate(chunks)]
        scorer = Mock(return_value=[0, 0, 0, 10])
        pipeline = RetrievalPipeline(chunks, rerank_fn=scorer)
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
        scorer.assert_called_once()
        scorer.reset_mock()
        pipeline.search("q", method="bm25")
        scorer.assert_not_called()

    def test_predict_batches_and_lazy_load(self):
        reranker = CrossEncoderReranker(batch_size=2)
        reranker.model = Mock()
        reranker.model.predict.return_value = [3]
        reranker.rerank("q", [{"text": "p", "score": 1, "rank": 1}])
        reranker.model.predict.assert_called_once_with(
            [("q", "p")], batch_size=2, show_progress_bar=False)

    def test_evaluation_runner_records_reranked_quality_and_settings(self):
        import run_retrieval
        chunks = [{"chunk_id": "a", "text": "alpha", "doc_id": "paper"},
                  {"chunk_id": "b", "text": "beta", "doc_id": "paper"}]
        data = {"chunks": chunks,
                "questions": [{"question_id": "q", "question": "alpha", "doc_id": "paper"}],
                "evidence": [{"question_id": "q", "matched_chunk_ids": ["b"]}]}
        def make_pipeline(*args, **kwargs):
            return RetrievalPipeline(*args, **kwargs,
                                     embed_fn=lambda texts: [[1, 0] for _ in texts],
                                     rerank_fn=lambda pairs: [int(text == "beta") for _, text in pairs])
        with tempfile.TemporaryDirectory() as folder:
            argv = ["run_retrieval.py", "--method", "all", "--top-k", "1",
                    "--candidate-k", "2", "--output-dir", folder]
            with patch("sys.argv", argv), patch.object(run_retrieval, "load_processed_split", return_value=data), patch.object(
                run_retrieval, "RetrievalPipeline", side_effect=make_pipeline
            ), contextlib.redirect_stdout(io.StringIO()):
                run_retrieval.main()
            summary = json.loads((Path(folder) / "qasper/validation/summary.json").read_text())
            self.assertEqual(set(summary["methods"]), {"bm25", "dense", "hybrid", "reranked"})
            self.assertEqual(summary["methods"]["reranked"]["metrics"]["recall@k"], 1)
            self.assertIn("reranker_setup_seconds", summary)
            self.assertEqual(summary["reranker"]["reranker_batch_size"], 16)


if __name__ == "__main__":
    unittest.main()
