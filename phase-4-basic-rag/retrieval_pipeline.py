
import sys
from pathlib import Path

# Locate and reuse the Phase 2 retrieval module
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PHASE_2_PATH = PROJECT_ROOT / "phase-2-vector-database"
sys.path.insert(0, str(PHASE_2_PATH))

from retrieval import retrieve_documents


def build_context(retrieved_documents):
    """Combine retrieved chunks into a context string."""

    context_parts = []

    for document in retrieved_documents:
        metadata = document["metadata"]

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")

        context_parts.append(
            f"""
Source: {source}
Page: {page}

Content:
{document["content"]}
"""
        )

    return "\n---\n".join(context_parts)


def retrieve_context(query, top_k=3):
    """Retrieve relevant chunks and construct context."""

    if not query.strip():
        raise ValueError("Query cannot be empty")

    documents = retrieve_documents(
        query=query,
        top_k=top_k
    )

    if not documents:
        return {
            "query": query,
            "documents": [],
            "context": ""
        }

    context = build_context(documents)

    return {
        "query": query,
        "documents": documents,
        "context": context
    }


if __name__ == "__main__":

    question = "What is a vector database?"

    result = retrieve_context(
        query=question,
        top_k=3
    )

    print("\nUSER QUESTION:")
    print(result["query"])

    print("\nRETRIEVED DOCUMENTS:")
    print("Total:", len(result["documents"]))

    print("\nCONSTRUCTED CONTEXT:")
    print(result["context"])
