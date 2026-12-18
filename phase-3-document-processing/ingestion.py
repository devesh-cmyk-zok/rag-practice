
import os
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from dotenv import load_dotenv
from google import genai
from google.genai import types

from document_extraction import extract_text
from chunking import chunk_pages


# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

if not GEMINI_API_KEY or not DATABASE_URL:
    raise ValueError("Missing GEMINI_API_KEY or DATABASE_URL in .env")

client = genai.Client(api_key=GEMINI_API_KEY)


def generate_embeddings(texts):
    """Generate document embeddings in batches."""

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    return [item.values for item in response.embeddings]


def ingest_document(file_path, document_id):
    """Extract, chunk, embed and store a document."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    print(f"\nProcessing: {path.name}")

    # 1. Extract text
    pages = extract_text(str(path))
    print("Pages extracted:", len(pages))

    if not pages:
        print("No extractable text found.")
        return 0

    # 2. Chunk the extracted pages
    chunks = chunk_pages(
        pages,
        document_id=document_id,
        source=path.name,
        chunk_size=500,
        overlap=100
    )

    print("Chunks created:", len(chunks))

    if not chunks:
        print("No chunks created.")
        return 0

    # 3. Generate embeddings in batches
    batch_size = 50
    records = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        texts = [chunk["content"] for chunk in batch]
        embeddings = generate_embeddings(texts)

        if len(embeddings) != len(batch):
            raise RuntimeError("Embedding count does not match chunk count")

        for chunk, embedding in zip(batch, embeddings):
            embedding_string = (
                "[" + ",".join(str(value) for value in embedding) + "]"
            )

            metadata = {
                "document_id": chunk["document_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"]
            }

            records.append((
                chunk["content"],
                Jsonb(metadata),
                embedding_string
            ))

        print(
            f"Embedded {min(start + len(batch), len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    # 4. Store everything in PostgreSQL
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO rag_documents
                    (content, metadata, embedding)
                VALUES (%s, %s, %s::vector)
                """,
                records
            )

    print("Successfully stored chunks in PostgreSQL!")
    print("Total chunks stored:", len(records))

    return len(records)


if __name__ == "__main__":
    document_path = Path(__file__).parent / "sample.pdf"

    ingest_document(
        file_path=document_path,
        document_id="doc_001"
    )
