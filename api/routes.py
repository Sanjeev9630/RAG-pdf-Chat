from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from rag.chunking import chunk_pages
from pydantic import BaseModel
from rag.pdf import extract_pages_from_pdf

from rag.openai_client import embed_texts, get_embedding_model
from rag.faiss_store import build_and_save_index


from pydantic import BaseModel, Field
from rag.openai_client import embed_query, generate_answer
from rag.faiss_store import load_index_and_meta, search_index


router = APIRouter()

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

class ChunkRequest(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 150


class ChatRequest(BaseModel):
    doc_id: str
    question: str = Field(min_length=1)
    top_k: int = 5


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


@router.post("/docs/{doc_id}/chunks")
async def create_chunks(doc_id: str, body: ChunkRequest) -> dict:
    doc_dir = DATA_DIR / doc_id
    pdf_path = doc_dir / "source.pdf"

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        pages = extract_pages_from_pdf(pdf_path)
        chunks = chunk_pages(
            pages=pages,
            chunk_size=body.chunk_size,
            chunk_overlap=body.chunk_overlap,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    preview = [
        {
            "chunk_id": c["chunk_id"],
            "page_number": c["page_number"],
            "chars": len(c["text"]),
            "text_preview": c["text"][:250],
        }
        for c in chunks[:5]
    ]

    return {
        "doc_id": doc_id,
        "chunk_size": body.chunk_size,
        "chunk_overlap": body.chunk_overlap,
        "total_chunks": len(chunks),
        "preview": preview,
        "message": "Chunks created successfully",
    }    


@router.post("/docs/{doc_id}/index")
async def index_document(doc_id: str, body: ChunkRequest) -> dict:
    doc_dir = DATA_DIR / doc_id
    pdf_path = doc_dir / "source.pdf"

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        pages = extract_pages_from_pdf(pdf_path)
        chunks = chunk_pages(
            pages=pages,
            chunk_size=body.chunk_size,
            chunk_overlap=body.chunk_overlap,
        )

        if not chunks:
            raise HTTPException(status_code=400, detail="No text chunks found in PDF")

        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts)

        result = build_and_save_index(
            doc_dir=doc_dir,
            embeddings=embeddings,
            chunks=chunks,
        )

        return {
            "doc_id": doc_id,
            "embedding_model": get_embedding_model(),
            "chunk_size": body.chunk_size,
            "chunk_overlap": body.chunk_overlap,
            "total_chunks": len(chunks),
            "vector_dimension": result["dimension"],
            "index_path": result["index_path"],
            "meta_path": result["meta_path"],
            "message": "Document indexed successfully",
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))    


@router.post("/chat")
async def chat_with_doc(body: ChatRequest) -> dict:
    doc_dir = DATA_DIR / body.doc_id
    try:
        index, meta = load_index_and_meta(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found for this doc_id")
    query_vec = embed_query(body.question)
    contexts = search_index(
        index=index,
        meta=meta,
        query_embedding=query_vec,
        top_k=body.top_k,
    )
    if not contexts:
        return {
            "doc_id": body.doc_id,
            "question": body.question,
            "answer": "I don't know based on this document.",
            "contexts": [],
        }
    answer = generate_answer(
        question=body.question,
        contexts=contexts,
    )
    return {
        "doc_id": body.doc_id,
        "question": body.question,
        "answer": answer,
        "contexts": [
            {
                "rank": c["rank"],
                "score": c["score"],
                "chunk_id": c["chunk_id"],
                "page_number": c["page_number"],
                "text_preview": c["text"][:250],
            }
            for c in contexts
        ],
    }        