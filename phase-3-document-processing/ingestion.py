
import os
import hashlib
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


def calculate_file_hash(file_path):
    """Generate a SHA-256 fingerprint of a document."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)

    return sha256.hexdigest()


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


def get_existing_document_hash(document_id):
    """Find the previously stored hash for a document."""

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT metadata ->> 'file_hash'
                FROM rag_documents
                WHERE metadata ->> 'document_id' = %s
                LIMIT 1
                """,
                (document_id,)
            )

            row = cur.fetchone()

    return row[0] if row else None


def ingest_document(file_path, document_id):
    """Extract, chunk, embed and store a document safely."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    print(f"\nProcessing: {path.name}")

    # 1. Calculate document hash
    file_hash = calculate_file_hash(path)

    # 2. Check whether the document already exists
    existing_hash = get_existing_document_hash(document_id)

    if existing_hash == file_hash:
        print("Document is unchanged. Skipping ingestion.")
        return 0

    if existing_hash:
        print("Document has changed. Updating existing chunks.")
    else:
        print("New document detected.")

    # 3. Extract text
    pages = extract_text(str(path))
    print("Pages extracted:", len(pages))

    if not pages:
        print("No extractable text found. Existing data was not changed.")
        return 0

    # 4. Create chunks with metadata
    chunks = chunk_pages(
        pages,
        document_id=document_id,
        source=path.name,
        chunk_size=500,
        overlap=100
    )

    print("Chunks created:", len(chunks))

    if not chunks:
        print("No chunks created. Existing data was not changed.")
        return 0

    # 5. Generate embeddings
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
                "chunk_id": chunk["chunk_id"],
                "file_hash": file_hash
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

    # 6. Replace old chunks and insert new chunks atomically
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                DELETE FROM rag_documents
                WHERE metadata ->> 'document_id' = %s
                """,
                (document_id,)
            )

            cur.executemany(
                """
                INSERT INTO rag_documents
                    (content, metadata, embedding)
                VALUES (%s, %s, %s::vector)
                """,
                records
            )

    print("Document successfully ingested!")
    print("Chunks stored:", len(records))

    return len(records)


if __name__ == "__main__":
    document_path = Path(__file__).parent / "sample.txt"

    ingest_document(
        file_path=document_path,
        document_id="doc_001"
    )
