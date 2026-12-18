
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

import numpy as np

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

sentences = [
    "How do I reset my password?",
    "I forgot my login credentials.",
    "The weather is beautiful today."
]

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sentences,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=768
    )
)

embeddings = response.embeddings

for i, embedding in enumerate(embeddings):
    print(f"\nSentence {i + 1}: {sentences[i]}")
    print("Dimensions:", len(embedding.values))
    print("First 5 values:", embedding.values[:5])

# Finding similarity
from sklearn.metrics.pairwise import cosine_similarity

vectors = [embedding.values for embedding in embeddings]

similarity_matrix = cosine_similarity(vectors)

print("\nCosine Similarity Matrix:")

for row in similarity_matrix:
    print([round(score, 4) for score in row])

dimensions = [len(embedding.values) for embedding in embeddings]

print("\nEmbedding dimensions:", dimensions)
print("All dimensions consistent:", len(set(dimensions)) == 1)

first_response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sentences[0],
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=768
    )
)

first_embedding = embeddings[0].values
second_embedding = first_response.embeddings[0].values

similarity = cosine_similarity(
    [first_embedding],
    [second_embedding]
)

print("\nConsistency Score:", similarity[0][0])