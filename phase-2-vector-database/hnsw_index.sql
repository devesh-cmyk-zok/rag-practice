-- Create HNSW index for cosine similarity search
CREATE INDEX IF NOT EXISTS rag_documents_embedding_hnsw
ON rag_documents
USING hnsw (embedding vector_cosine_ops)
WITH (
    m = 16,
    ef_construction = 64
);

-- Configure search breadth for the current session
SET hnsw.ef_search = 40;

-- Verify index creation
SELECT indexname, indexdef
FROM pg_indexes
WHERE tablename = 'rag_documents';