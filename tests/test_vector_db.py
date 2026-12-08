"""Offline contracts plus optional real PostgreSQL/pgvector integration tests."""
import os
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from retrieval.pipeline import RetrievalPipeline
from retrieval.vector_db import PgVectorRetriever, collection_identity, vector_literal


CHUNKS = [{"chunk_id": "a", "doc_id": "paper1", "document_id": "paper1", "text": "alpha"},
          {"chunk_id": "b", "doc_id": "paper2", "document_id": "paper2", "text": "beta"},
          {"chunk_id": "c", "doc_id": "paper1", "document_id": "paper1", "text": "gamma"}]
VECTORS = np.array([[1, 0, 0], [0.8, 0.6, 0], [0, 0, 1]], dtype=np.float32)


class VectorContracts(unittest.TestCase):
    def test_portable_identity_detects_corpus_model_and_namespace_changes(self):
        identity = collection_identity(CHUNKS, "model", "qasper/validation")
        self.assertEqual(identity, collection_identity(CHUNKS[::-1], "model", "qasper/validation"))
        for chunks, model, namespace in (
            ([{**CHUNKS[0], "text": "changed"}] + CHUNKS[1:], "model", "qasper/validation"),
            (CHUNKS, "other", "qasper/validation"), (CHUNKS, "model", "qasper/test")):
            self.assertNotEqual(identity, collection_identity(chunks, model, namespace))

    def test_rejects_bad_vectors_and_duplicate_ids(self):
        for vector in ([0, 0], [float("nan"), 1], [[1, 2]], [1]):
            with self.assertRaises(ValueError):
                vector_literal(vector, 2)
        with self.assertRaises(ValueError):
            collection_identity([CHUNKS[0], CHUNKS[0]], "model", "split")

    def retriever(self, mode="exact"):
        conn = MagicMock()
        digest = collection_identity(CHUNKS, "model", "split")[1]
        conn.execute.return_value.fetchone.return_value = (3, 3, True, digest)
        embed = Mock(return_value=[[1, 0, 0]])
        return PgVectorRetriever(CHUNKS, model="model", cache_namespace="split",
                                 connection=conn, embed_fn=embed, search_mode=mode), conn, embed

    def test_exact_filter_parameterization_provenance_and_query_only_embedding(self):
        retriever, conn, embed = self.retriever("hnsw")
        embed.assert_not_called()
        conn.execute.return_value.fetchall.return_value = [(CHUNKS[0], 0.25)]
        result = retriever.search("question", 5, "paper'1")
        statement, params = conn.execute.call_args.args
        self.assertIn("WHERE document_id = %s", statement.as_string())
        self.assertIn("+ 0, chunk_id", statement.as_string())
        self.assertIn("paper'1", params)
        self.assertNotIn("paper'1", statement.as_string())
        self.assertEqual(result, [{**CHUNKS[0], "score": 0.75, "rank": 1}])
        embed.assert_called_once_with(["question"])
        self.assertEqual(retriever.search(" "), [])

    def test_hnsw_global_query_uses_indexable_order(self):
        retriever, conn, _ = self.retriever("hnsw")
        conn.execute.return_value.fetchall.return_value = []
        retriever.search("question", 5)
        statement = conn.execute.call_args.args[0].as_string()
        self.assertNotIn("+ 0", statement)
        self.assertNotIn("WHERE", statement)

    def test_pipeline_routes_hybrid_to_database_without_numpy_corpus_load(self):
        with patch("retrieval.vector_db.PgVectorRetriever") as pg, patch("retrieval.pipeline.DenseRetriever") as dense:
            pg.return_value.search.return_value = [{**CHUNKS[1], "score": 1.0, "rank": 1}]
            pipeline = RetrievalPipeline(CHUNKS, dense_backend="pgvector")
            self.assertTrue(pipeline.search("alpha", method="hybrid"))
            dense.assert_not_called()
            pipeline.close()
            pg.return_value.close.assert_called_once()

    def test_pipeline_reranks_candidates_from_pgvector_hybrid(self):
        with patch("retrieval.vector_db.PgVectorRetriever") as pg:
            pg.return_value.search.return_value = [{**CHUNKS[1], "score": 1.0, "rank": 1}]
            pipeline = RetrievalPipeline(CHUNKS, dense_backend="pgvector", rerank=True)
            reranker = Mock()
            reranker.rerank.side_effect = lambda query, candidates, texts, top_k: candidates[:top_k]
            pipeline._get_reranker = Mock(return_value=reranker)
            hits = pipeline.search("alpha", top_k=1, method="hybrid", candidate_k=3)
            self.assertEqual(len(hits), 1)
            pg.return_value.search.assert_called_once_with("alpha", 3, None)
            _, candidates, texts, top_k = reranker.rerank.call_args.args
            self.assertEqual(texts, [candidate["text"] for candidate in candidates])
            self.assertEqual(top_k, 1)
            pipeline.close()
            pg.return_value.close.assert_called_once()

    def test_e2e_accepts_vector_and_existing_retrieval_options(self):
        from run_e2equery import parse_args
        argv = ["run_e2equery.py", "--dataset", "hotpot", "--split", "validation",
                "--dense-backend", "pgvector", "--rerank", "--hops", "2"]
        with patch("sys.argv", argv):
            args = parse_args()
        self.assertEqual(args.dense_backend, "pgvector")
        self.assertTrue(args.rerank)
        self.assertEqual(args.hops, 2)

    def test_missing_collection_closes_owned_connection(self):
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = None
        with patch("retrieval.vector_db.connect_database", return_value=conn):
            with self.assertRaisesRegex(ValueError, "index_vectors"):
                PgVectorRetriever(CHUNKS)
        conn.close.assert_called_once()

    def test_runner_uses_database_without_requiring_npy_and_records_backend(self):
        import run_retrieval
        data = {"chunks": CHUNKS,
                "questions": [{"question_id": "q", "question": "alpha", "doc_id": "paper1"}],
                "evidence": [{"question_id": "q", "matched_chunk_ids": ["a"]}]}
        with tempfile.TemporaryDirectory() as folder:
            argv = ["run_retrieval.py", "--method", "all", "--dense-backend", "pgvector",
                    "--vector-search", "hnsw", "--vector-ef-search", "42",
                    "--reranker-device", "cpu", "--require-cache", "--output-dir", folder]
            with patch("sys.argv", argv), patch.object(run_retrieval, "load_processed_split", return_value=data), patch(
                "retrieval.vector_db.PgVectorRetriever"
            ) as pg, patch("retrieval.pipeline.DenseRetriever") as dense, patch.object(
                run_retrieval, "RetrievalPipeline", wraps=RetrievalPipeline
            ) as pipeline, contextlib.redirect_stdout(io.StringIO()):
                pg.return_value.search.return_value = [{**CHUNKS[0], "score": 1, "rank": 1}]
                run_retrieval.main()
                dense.assert_not_called()
                pg.return_value.close.assert_called_once()
                self.assertEqual(pg.call_args.kwargs["search_mode"], "hnsw")
                self.assertEqual(pg.call_args.kwargs["ef_search"], 42)
                self.assertEqual(pipeline.call_args.kwargs["reranker_device"], "cpu")
            summary = json.loads((Path(folder) / "qasper/validation/summary.json").read_text())
            self.assertEqual(summary["dense_backend"], "pgvector")
            self.assertEqual(summary["methods"]["dense"]["metrics"]["recall@k"], 1)
            self.assertNotIn("VECTOR_DATABASE_URL", json.dumps(summary))


@unittest.skipUnless(os.environ.get("TEST_VECTOR_DATABASE_URL"), "Set TEST_VECTOR_DATABASE_URL for live pgvector tests")
class PgVectorIntegration(unittest.TestCase):
    def setUp(self):
        import psycopg
        from psycopg import sql
        self.conn = psycopg.connect(os.environ["TEST_VECTOR_DATABASE_URL"], autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        self.schema = "rag_test_" + uuid.uuid4().hex
        self.conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(self.schema)))

    def tearDown(self):
        from psycopg import sql
        self.conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.conn.close()

    def test_import_reopen_cosine_parity_filter_and_idempotency(self):
        table = PgVectorRetriever.index(CHUNKS, VECTORS, "model", "split", True, self.conn)
        self.assertEqual(table, PgVectorRetriever.index(CHUNKS[::-1], VECTORS[::-1], "model", "split", True, self.conn))
        embed = Mock(return_value=[[1, 0, 0]])
        store = PgVectorRetriever(CHUNKS, "model", "split", embed, connection=self.conn)
        hits = store.search("query", 3)
        self.assertEqual([h["chunk_id"] for h in hits], ["a", "b", "c"])
        np.testing.assert_allclose([h["score"] for h in hits], [1, 0.8, 0], atol=1e-6)
        self.assertEqual([h["chunk_id"] for h in store.search("query", 5, "paper1")], ["a", "c"])
        self.assertEqual(store.search("query", 5, "missing"), [])
        approximate = PgVectorRetriever(CHUNKS, "model", "split", embed, "hnsw", connection=self.conn)
        self.assertEqual(approximate.search("query", 1)[0]["chunk_id"], "a")
        with self.assertRaisesRegex(ValueError, "checksum"):
            PgVectorRetriever.index(CHUNKS, VECTORS * 2, "model", "split", connection=self.conn)


if __name__ == "__main__":
    unittest.main()
