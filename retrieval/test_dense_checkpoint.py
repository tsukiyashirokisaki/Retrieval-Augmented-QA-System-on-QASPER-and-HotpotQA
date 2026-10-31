"""Offline checkpoint tests; no Ollama calls required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from retrieval.dense import DenseRetriever
from retrieval.pipeline import RetrievalPipeline


class DenseCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [{"chunk_id": str(i), "text": str(i)} for i in range(5)]

    @staticmethod
    def embed(texts):
        return [[float(text) + 1, 1] for text in texts]

    def test_resume_after_interrupt_with_different_batch_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def interrupt(texts):
                calls.append(texts)
                if len(calls) == 2:
                    raise KeyboardInterrupt()
                return self.embed(texts)

            with patch.object(DenseRetriever, "_ollama_embed", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    DenseRetriever(self.chunks, batch_size=2, cache_dir=tmp)
            self.assertEqual(len(list(Path(tmp).glob("*.parts/*.npy"))), 1)
            self.assertEqual(len(list(Path(tmp).glob("*.npy"))), 0)
            # Incomplete atomic-write leftovers must not count as completed chunks.
            part_dir = next(Path(tmp).glob("*.parts"))
            (part_dir / "ignored.npy.tmp").write_bytes(b"incomplete")
            with patch.object(DenseRetriever, "_ollama_embed", side_effect=self.embed) as embed:
                resumed = DenseRetriever(self.chunks, batch_size=3, cache_dir=tmp)
                embed.assert_called_once_with(["2", "3", "4"])
            expected = DenseRetriever._normalize(np.asarray(self.embed([str(i) for i in range(5)])))
            np.testing.assert_allclose(resumed.vectors, expected)
            with patch.object(DenseRetriever, "_ollama_embed") as embed:
                cached = DenseRetriever(self.chunks, cache_dir=tmp)
                embed.assert_not_called()
            np.testing.assert_allclose(cached.vectors, expected)

    def test_bad_batch_does_not_advance_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(DenseRetriever, "_ollama_embed", return_value=[[float("nan"), 1]]):
                with self.assertRaises(ValueError):
                    DenseRetriever(self.chunks, batch_size=2, cache_dir=tmp)
            self.assertEqual(list(Path(tmp).glob("*.parts/*.npy")), [])

    def test_changed_corpus_does_not_reuse_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(DenseRetriever, "_ollama_embed", side_effect=self.embed):
                DenseRetriever(self.chunks, cache_dir=tmp)
            changed = [{**c, "text": "9"} for c in self.chunks]
            with patch.object(DenseRetriever, "_ollama_embed", side_effect=self.embed) as embed:
                DenseRetriever(changed, cache_dir=tmp)
                embed.assert_called_once()

    def test_pipeline_passes_batch_size(self):
        with patch("retrieval.pipeline.DenseRetriever") as dense:
            pipeline = RetrievalPipeline(self.chunks, embedding_batch_size=7)
            pipeline._get_dense()
            self.assertEqual(dense.call_args.kwargs["batch_size"], 7)


if __name__ == "__main__":
    unittest.main()
