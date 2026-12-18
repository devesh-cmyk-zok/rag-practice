
from document_extraction import extract_text


def chunk_text(text, chunk_size=500, overlap=100):
    if not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks



def chunk_pages(
    pages,
    document_id,
    source,
    chunk_size=500,
    overlap=100
):
    all_chunks = []
    chunk_id = 1

    for page in pages:
        page_chunks = chunk_text(
            page["content"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for content in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "source": source,
                "page": page["page"],
                "content": content
            })

            chunk_id += 1

    return all_chunks



if __name__ == "__main__":
    file_path = "sample.pdf"

    pages = extract_text(file_path)

    chunks = chunk_pages(
        pages,
        document_id="doc_001",
        source=file_path,
        chunk_size=500,
        overlap=100
    )

    print("Total chunks:", len(chunks))

    for chunk in chunks:
        print("\nChunk ID:", chunk["chunk_id"])
        print("Document ID:", chunk["document_id"])
        print("Source:", chunk["source"])
        print("Page:", chunk["page"])
        print("Content:", chunk["content"])

