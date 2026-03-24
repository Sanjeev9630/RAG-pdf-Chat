from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader


def extract_pages_from_pdf(pdf_path: Path) -> List[Dict]:
    """
    Extract text pages by page from a PDF.

    Returns list like:
    [
        {"page_number": 1, "text": "..."},
        {"page_number": 1, "text": "..."},
        ...
    ] 
    
    """

    reader = PdfReader(str(pdf_path))
    pages: List[Dict] = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        pages.append({"page_number": i, "text": text})

    return pages