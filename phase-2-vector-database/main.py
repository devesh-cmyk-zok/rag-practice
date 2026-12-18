
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import psycopg
from psycopg.types.json import Jsonb

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

DATABASE_URL = os.getenv("DATABASE_URL")

# Our knowledge base
documents = [
    "RAG retrieves relevant information before generating an answer.",
    "Vector databases store embeddings and support semantic similarity search.",
    "Weather forecasts predict rainfall, temperature and atmospheric conditions."
]

# Store document embeddings
with psycopg.connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:

        # Remove previous copies of this experiment
        cur.execute(
            "DELETE FROM rag_documents WHERE metadata->>'source' = %s",
            ("semantic-search-demo",)
        )

        for text in documents:

            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=768
                )
            )

            embedding = response.embeddings[0].values

            embedding_string = "[" + ",".join(
                str(value) for value in embedding
            ) + "]"

            cur.execute(
                """
                INSERT INTO rag_documents
                (content, metadata, embedding)
                VALUES (%s, %s, %s::vector)
                """,
                (
                    text,
                    Jsonb({"source": "semantic-search-demo"}),
                    embedding_string
                )
            )

    print("Documents stored successfully!")

# New user query
query = "How does RAG find useful information?"

# Generate query embedding
query_response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=768
    )
)

query_embedding = query_response.embeddings[0].values

query_vector = "[" + ",".join(
    str(value) for value in query_embedding
) + "]"

# Search the vector database
with psycopg.connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT
                id,
                content,
                embedding <=> %s::vector AS distance
            FROM rag_documents
            WHERE metadata->>'source' = %s
            ORDER BY embedding <=> %s::vector ASC
            LIMIT 3
            """,
            (
                query_vector,
                "semantic-search-demo",
                query_vector
            )
        )

        results = cur.fetchall()

        print("\nUser query:", query)
        print("\nMost relevant documents:")

        for result in results:
            print("\nContent:", result[1])
            print("Cosine distance:", round(result[2], 4))
