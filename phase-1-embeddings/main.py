
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key from .env
load_dotenv()

# Initialize Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Sample text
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

# Extract vector
embedding = response.embeddings[0].values

print("Embedding generated successfully!")
print("Dimensions:", len(embedding))
print("First 10 values:", embedding[:10])
