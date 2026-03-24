# RAG PDF Chat (FastAPI + OpenAI + FAISS)

A beginner-friendly backend-only RAG project in Python.

## Stack
- FastAPI
- OpenAI API (embeddings + chat)
- FAISS (vector search)
- PyPDF (PDF text extraction)

## Current Milestones
- [x] Milestone 1: FastAPI app + `/` + `/health`
- [x] Milestone 2: Upload PDF via `POST /docs`
- [x] Milestone 3: Extract page-wise text via `POST /docs/{doc_id}/extract`
- [ ] Milestone 4: Chunking
- [ ] Milestone 5: Embeddings + FAISS index
- [ ] Milestone 6: Chat endpoint (single-turn RAG)

## Project Structure
```text
rag-pdf-chat/
  api/
    main.py
    routes.py
  rag/
    pdf.py
    chunking.py
    openai_client.py
    faiss_store.py
  data/
  .env
  .gitignore
  requirements.txt
  README.md