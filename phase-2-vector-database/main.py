
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import psycopg
from psycopg.types.json import Jsonb

# Load environment variables
load_dotenv()

# Initialize Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Get database connection string
DATABASE_URL = os.getenv("DATABASE_URL")

# Text we want to store
text = "RAG retrieves relevant information before generating an answer."

# Generate embedding
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=text,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=768
    )
)

embedding = response.embeddings[0].values

# Convert embedding into pgvector-compatible text
embedding_string = "[" + ",".join(
    str(value) for value in embedding
) + "]"

# Store text, metadata and embedding
with psycopg.connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rag_documents
            (content, metadata, embedding)
            VALUES (%s, %s, %s::vector)
            """,
            (
                text,
                Jsonb({
                    "source": "python",
                    "category": "rag"
                }),
                embedding_string
            )
        )

print("Document and embedding stored successfully!")
print("Embedding dimensions:", len(embedding))

