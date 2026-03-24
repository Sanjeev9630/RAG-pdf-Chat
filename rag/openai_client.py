import os
from typing import List

from openai import OpenAI


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing. Set it in .env")
    return OpenAI(api_key=api_key)


def get_embedding_model() -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Create embeddings for a list of texts in one API call.
    Returns embeddings in same order as input texts.
    """
    if not texts:
        return []

    client = get_openai_client()
    model = get_embedding_model()

    response = client.embeddings.create(
        model=model,
        input=texts,
    )

    return [item.embedding for item in response.data]