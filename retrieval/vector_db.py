"""Persistent pgvector collections; query-time search never embeds the corpus."""
import hashlib
import json
import os

import numpy as np


def add_vector_arguments(parser):
    parser.add_argument("--dense-backend", choices=["numpy", "pgvector"], default="numpy")
    parser.add_argument("--vector-search", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("--vector-ef-search", type=int, default=100)


def vector_options(args):
    return {"dense_backend": args.dense_backend, "vector_search": args.vector_search,
            "vector_ef_search": args.vector_ef_search}


def collection_identity(chunks, model, namespace):
    # All provenance is part of identity, so stored results cannot return stale metadata.
    rows = sorted(chunks, key=lambda c: c["chunk_id"])
    if not rows or len({c["chunk_id"] for c in rows}) != len(rows):
        raise ValueError("A collection requires nonempty chunks with unique IDs")
    payload = {"version": 1, "model": model, "namespace": namespace, "chunks": rows}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":")).encode()).hexdigest()
    return "rag_vectors_" + digest[:32], digest


def vector_literal(vector, dimension=None):
    vector = np.asarray(vector, dtype=np.float32)
    if (vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all()
            or not np.any(vector) or (dimension is not None and vector.size != dimension)):
        raise ValueError("Expected a finite, nonzero embedding with matching dimensions")
    return "[" + ",".join(str(float(v)) for v in vector) + "]"


def connect_database():
    import psycopg
    dsn = os.environ.get("VECTOR_DATABASE_URL")
    if not dsn:
        raise ValueError("Set VECTOR_DATABASE_URL to your PostgreSQL connection URL")
    return psycopg.connect(dsn, autocommit=True)


class PgVectorRetriever:
    def __init__(self, chunks, model="embeddinggemma:300m", cache_namespace="default",
                 embed_fn=None, search_mode="exact", ef_search=100, connection=None):
        if search_mode not in ("exact", "hnsw") or not 1 <= ef_search <= 1000:
            raise ValueError("Use exact/hnsw search and ef_search between 1 and 1000")
        self.table, self.digest = collection_identity(chunks, model, cache_namespace)
        self.model, self.namespace = model, cache_namespace
        self.embed_fn = embed_fn or self._ollama_embed
        self.search_mode, self.ef_search = search_mode, ef_search
        self.connection = connection if connection is not None else connect_database()
        self._owns_connection = connection is None
        try:
            row = self.connection.execute(
                "SELECT dimension, chunk_count, hnsw, fingerprint FROM rag_vector_collections WHERE name = %s",
                (self.table,)).fetchone()
            if row is None or row[1] != len(chunks) or row[3] != self.digest:
                raise ValueError("Matching vector collection not found; run python -m retrieval.index_vectors first")
            self.dimension = row[0]
            if search_mode == "hnsw" and not row[2]:
                raise ValueError("This collection has no HNSW index; rerun index_vectors with --hnsw")
        except Exception as exc:
            self.close()
            if getattr(exc, "sqlstate", None) == "42P01":
                raise ValueError("Vector database is not initialized; run python -m retrieval.index_vectors first") from exc
            raise

    def _ollama_embed(self, texts):
        import ollama
        return ollama.embed(model=self.model, input=texts)["embeddings"]

    @staticmethod
    def index(chunks, vectors, model, namespace, hnsw=False, connection=None):
        """Atomically create a versioned collection or reuse an identical import."""
        from psycopg import sql
        table, digest = collection_identity(chunks, model, namespace)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Expected one embedding row per chunk")
        dimension = vectors.shape[1]
        if not 1 <= dimension <= (2000 if hnsw else 16000):
            raise ValueError("pgvector supports up to 16000 dimensions; vector HNSW supports up to 2000")
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Embeddings must be finite and nonzero")
        canonical_order = sorted(range(len(chunks)), key=lambda i: chunks[i]["chunk_id"])
        checksum = hashlib.sha256(vectors[canonical_order].tobytes()).hexdigest()
        conn = connection if connection is not None else connect_database()
        try:
            with conn.transaction():
                # Serializes imports, including initial schema creation.
                conn.execute("SELECT pg_advisory_xact_lock(64006400)")
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.execute("""CREATE TABLE IF NOT EXISTS rag_vector_collections (
                    name text PRIMARY KEY, fingerprint text NOT NULL, model text NOT NULL,
                    namespace text NOT NULL, dimension integer NOT NULL,
                    chunk_count integer NOT NULL, hnsw boolean NOT NULL,
                    vectors_sha256 text NOT NULL)""")
                existing = conn.execute("SELECT fingerprint, dimension, vectors_sha256 FROM rag_vector_collections WHERE name = %s",
                                        (table,)).fetchone()
                if existing and existing != (digest, dimension, checksum):
                    raise ValueError("Existing collection identity/dimension/vector checksum mismatch")
                if not existing:
                    conn.execute(sql.SQL("CREATE TABLE {} (chunk_id text PRIMARY KEY, document_id text, metadata jsonb NOT NULL, embedding vector({}))").format(
                        sql.Identifier(table), sql.Literal(dimension)))
                    with conn.cursor() as cursor:
                        with cursor.copy(sql.SQL("COPY {} (chunk_id, document_id, metadata, embedding) FROM STDIN").format(sql.Identifier(table))) as copy:
                            for chunk, vector in zip(chunks, vectors):
                                copy.write_row((chunk["chunk_id"], chunk.get("document_id", chunk.get("doc_id")),
                                                json.dumps(chunk, ensure_ascii=False), vector_literal(vector)))
                    conn.execute(sql.SQL("CREATE INDEX ON {} (document_id)").format(sql.Identifier(table)))
                    conn.execute("INSERT INTO rag_vector_collections VALUES (%s,%s,%s,%s,%s,%s,false,%s)",
                                 (table, digest, model, namespace, dimension, len(chunks), checksum))
                if hnsw:
                    conn.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)").format(
                        sql.Identifier(table + "_hnsw"), sql.Identifier(table)))
                    conn.execute("UPDATE rag_vector_collections SET hnsw = true WHERE name = %s", (table,))
                conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(table)))
            return table
        finally:
            if connection is None:
                conn.close()

    def search(self, query, top_k=5, document_id=None):
        from psycopg import sql
        if top_k <= 0 or not query.strip():
            return []
        embeddings = np.asarray(self.embed_fn([query]), dtype=np.float32)
        if embeddings.shape != (1, self.dimension):
            raise ValueError("Query embedding must contain one vector matching the collection dimension")
        vector = vector_literal(embeddings[0], self.dimension)
        # Exact document-restricted search avoids ANN post-filtering losing results.
        exact = self.search_mode == "exact" or document_id is not None
        where = sql.SQL(" WHERE document_id = %s") if document_id is not None else sql.SQL("")
        # + 0 prevents the ANN index from satisfying this ORDER BY, while still
        # allowing PostgreSQL to use the document_id B-tree for filtering.
        tie = sql.SQL(" + 0, chunk_id") if exact else sql.SQL("")
        statement = sql.SQL("SELECT metadata, embedding <=> %s::vector AS distance FROM {}{} ORDER BY (embedding <=> %s::vector){} LIMIT %s").format(
            sql.Identifier(self.table), where, tie)
        params = [vector] + ([document_id] if document_id is not None else []) + [vector, top_k]
        with self.connection.transaction():
            if not exact:
                self.connection.execute("SELECT set_config('hnsw.ef_search', %s, true)",
                                        (str(min(1000, max(self.ef_search, top_k))),))
            rows = self.connection.execute(statement, params).fetchall()
        return [{**metadata, "score": 1.0 - float(distance), "rank": rank}
                for rank, (metadata, distance) in enumerate(rows, 1)]

    def close(self):
        if self._owns_connection:
            self.connection.close()
