import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.build_qasper_vectors_resumable import build_batches


class ResumableEmbeddingTests(unittest.TestCase):
    def test_interrupted_batch_is_reused_without_reembedding(self):
        chunks = [{"text": text} for text in ("a", "bb", "ccc")]
        calls = []

        def fail_on_second(texts):
            calls.append(list(texts))
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            return [[len(t), 1] for t in texts]

        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                build_batches(chunks, "m", "qasper/test", "digest", temp, fail_on_second, batch_size=2)
            resumed = []

            def embed(texts):
                resumed.append(list(texts))
                return [[len(t), 1] for t in texts]

            vectors = build_batches(chunks, "m", "qasper/test", "digest", temp, embed, batch_size=2)
            self.assertEqual(resumed, [["ccc"]])
            np.testing.assert_array_equal(vectors, [[1, 1], [2, 1], [3, 1]])
            with self.assertRaisesRegex(ValueError, "identity changed"):
                build_batches(chunks, "m", "qasper/test", "another-digest", temp, embed, batch_size=2)

    def test_corrupt_checkpoint_is_rejected(self):
        chunks = [{"text": "a"}]
        with tempfile.TemporaryDirectory() as temp:
            build_batches(chunks, "m", "qasper/test", "digest", temp, lambda _: [[1, 2]], batch_size=1)
            with (Path(temp) / "batch-00000.npy").open("wb") as stream:
                np.save(stream, np.array([[9, 9]], dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Invalid embedding checkpoint"):
                build_batches(chunks, "m", "qasper/test", "digest", temp, lambda _: [[1, 2]], batch_size=1)


if __name__ == "__main__":
    unittest.main()
