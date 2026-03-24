from fastapi import FastAPI
from dotenv import load_dotenv

from api.routes import router

load_dotenv()

app = FastAPI(
    title="RAG PDF Chat API",
    version="0.1.0",
    description="Backend API for PDF-based RAG chat (single-turn)."
)

app.include_router(router)


@app.get("/")
def root() -> dict:
    return {"message": "RAG PDF Chat API is running"}

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}    