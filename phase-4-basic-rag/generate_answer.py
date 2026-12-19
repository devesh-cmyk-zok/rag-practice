
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retrieval_pipeline import retrieve_context
from prompt import build_prompt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")


client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=20000,
        retry_options=types.HttpRetryOptions(attempts=1)
    )
)

MODEL = "gemini-3.5-flash-lite"


def generate_answer(question, top_k=3):

    # Step 1: Retrieve relevant chunks
    print("1. Retrieving documents...", flush=True)

    result = retrieve_context(question, top_k=top_k)
    documents = result["documents"]

    if not documents:
        return {
            "answer": "I don't have enough information in the provided documents.",
            "sources": []
        }

    # Step 2: Build grounded prompt
    print("2. Building prompt...", flush=True)

    prompt = build_prompt(
        question=question,
        context=result["context"]
    )

    # Step 3: Generate answer using Gemini
    print("3. Sending request to Gemini...", flush=True)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    answer = response.text or ""

    print("4. Gemini responded!", flush=True)

    # Step 4: Extract citation numbers
    cited_numbers = sorted({
        int(number)
        for number in re.findall(r"\[(\d+)\]", answer)
    })

    # Step 5: Map citations to original documents
    sources = []

    for number in cited_numbers:
        if 1 <= number <= len(documents):

            metadata = documents[number - 1]["metadata"] or {}

            sources.append({
                "citation": f"[{number}]",
                "source": metadata.get("source", "Unknown"),
                "page": metadata.get("page", "Unknown")
            })

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    question = "How does RAG retrieve relevant information?"

    result = generate_answer(question, top_k=3)

    print("\nQUESTION:")
    print(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:
        print(
            f'{source["citation"]} '
            f'{source["source"]} — Page {source["page"]}'
        )
