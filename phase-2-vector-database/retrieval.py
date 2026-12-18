
import os
from dotenv import load_dotenv

from google import genai
from google.genai import types

import psycopg


# Load environment variables
load_dotenv()

# Initialize Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Database connection string
DATABASE_URL = os.getenv("DATABASE_URL")


def retrieve_documents(query, top_k=3):

    # Validate input
    if not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    # Step 1: Generate query embedding
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    query_embedding = response.embeddings[0].values

    # Convert embedding into pgvector format
    query_vector = (
        "[" + ",".join(str(value) for value in query_embedding) + "]"
    )

    # Step 2: Search PostgreSQL
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    id,
                    content,
                    metadata,
                    embedding <=> %s::vector AS distance
                FROM rag_documents
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (query_vector, query_vector, top_k)
            )

            rows = cur.fetchall()

    # Step 3: Format results
    results = []

    for row in rows:
        results.append({
            "id": row[0],
            "content": row[1],
            "metadata": row[2],
            "distance": row[3]
        })

    return results


# Test the reusable function
if __name__ == "__main__":

    queries = [
        "How does RAG retrieve relevant information?",
        "What is a vector database?",
        "How does weather forecasting work?"
    ]

    for query in queries:

        print("\nQUERY:", query)

        results = retrieve_documents(query, top_k=2)

        for result in results:
            print("Content:", result["content"])
            print("Distance:", round(result["distance"], 4))
