
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from retrieval_pipeline import retrieve_context
from prompt import build_prompt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.8-flash"


def generate_answer(question, top_k=3):
    # Step 1: Retrieve relevant chunks
    result = retrieve_context(question, top_k=top_k)
    documents = result["documents"]

    if not documents:
        return {
            "answer": "I don't have enough information in the provided documents.",
            "sources": []
        }

    # Step 2: Build grounded prompt
    prompt = build_prompt(
        question=question,
        context=result["context"]
    )

    # Step 3: Generate answer
    interaction = client.interactions.create(
        model=MODEL,
        input=prompt
    )

    answer = interaction.output_text

    # Step 4: Find citations used in the answer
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

    result = generate_answer(question)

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
