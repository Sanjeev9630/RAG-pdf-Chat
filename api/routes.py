from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from rag.pdf import extract_pages_from_pdf

router = APIRouter()

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/docs")
async def upload_pdf(file: UploadFile = File(...)) -> dict:
    # Validate file type
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    doc_id = str(uuid4())
    doc_dir = DATA_DIR / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = doc_dir / "source.pdf"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    pdf_path.write_bytes(content)

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "saved_path": str(pdf_path),
        "message": "PDF uploaded successfully",
    }

@router.post("/docs/{doc_id}/extract")
async def extract_pages(doc_id: str) -> dict:
    doc_dir = DATA_DIR / doc_id
    pdf_path = doc_dir / "source.pdf"

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF not found")

    pages = extract_pages_from_pdf(pdf_path)
    total_pages = len(pages)
    pages_with_text = sum(1 for p in pages if p["text"])        

    # Keep response small: only preview first 3 pages
    preview = [
        {
            "page_number": p["page_number"],
            "chars": len(p["text"]),
            "text_preview": p["text"][:300],
        }
        for p in pages[:3]
    ]
    return {
        "doc_id": doc_id,
        "total_pages": total_pages,
        "pages_with_text": pages_with_text,
        "preview": preview,
        "message": "PDF text extracted successfully",
    }