from io import BytesIO


def _read_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore")


def _read_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError(
            "PDF support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc


def _read_docx(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ValueError(
            "DOCX support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        doc = Document(BytesIO(data))
        return "\n".join(paragraph.text for paragraph in doc.paragraphs)
    except Exception as exc:
        raise ValueError(f"Could not read DOCX: {exc}") from exc


def load_text(filename: str, data: bytes) -> str:
    """Return the plain-text content of an uploaded file.

    Supported extensions: .txt, .pdf, .docx.
    Raises:
        ValueError - unsupported type or no readable text found.
    """
    name = filename.lower()

    if name.endswith(".txt"):
        text = _read_txt(data)
    elif name.endswith(".pdf"):
        text = _read_pdf(data)
    elif name.endswith(".docx"):
        text = _read_docx(data)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    if not text.strip():
        raise ValueError(
            f"No readable text found in {filename}. "
            "If it's a scanned PDF, it has no selectable text to extract."
        )
    return text


# -------------------------------------------------------------------------
# Simple self-test (run `python file_loader.py` to see it work)
if __name__ == "__main__":
    demo = load_text("demo.txt", b"Chroma stores vectors. RAG retrieves them.")
    print("load_text() returned:", repr(demo))
