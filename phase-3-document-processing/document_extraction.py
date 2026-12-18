
from pathlib import Path
from pypdf import PdfReader


def extract_text(file_path):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extracted_pages = []

    # Handle PDF files
    if path.suffix.lower() == ".pdf":

        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():
                extracted_pages.append({
                    "page": page_number,
                    "content": text.strip()
                })

    # Handle TXT files
    elif path.suffix.lower() == ".txt":

        text = path.read_text(encoding="utf-8")

        if text.strip():
            extracted_pages.append({
                "page": 1,
                "content": text.strip()
            })

    else:
        raise ValueError("Only PDF and TXT files are supported")

    return extracted_pages


# Test the extraction function
if __name__ == "__main__":

    results = extract_text("sample.txt")

    print("Total extracted pages:", len(results))

    for page in results:
        print(f"\nPage {page['page']}:")
        print(page["content"][:500])
