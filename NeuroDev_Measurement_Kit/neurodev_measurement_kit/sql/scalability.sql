-- Run only in a dedicated benchmark database/schema, never against production data.
CREATE EXTENSION IF NOT EXISTS vector;

-- Adjust vector(1024) to the actual BGE-M3 embedding dimension returned by your configured API.
CREATE TABLE IF NOT EXISTS neurodev_benchmark_memories (
    memory_id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(1024) NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Exact search baseline: force sequential scan for benchmark comparison.
-- Set enable_indexscan=off and enable_bitmapscan=off in the benchmark transaction.
SELECT memory_id
FROM neurodev_benchmark_memories
ORDER BY embedding <=> %(query_vector)s::vector
LIMIT 5;

-- IVFFlat: create after loading rows; lists should be tuned to dataset size.
CREATE INDEX IF NOT EXISTS neurodev_benchmark_ivfflat
ON neurodev_benchmark_memories USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- HNSW
CREATE INDEX IF NOT EXISTS neurodev_benchmark_hnsw
ON neurodev_benchmark_memories USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- For HNSW queries, set hnsw.ef_search = 40 (record the value in your report).
-- For IVFFlat queries, set ivfflat.probes = 10 (record the value in your report).
