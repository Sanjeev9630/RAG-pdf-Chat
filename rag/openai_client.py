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


def get_chat_model() -> str:
    return os.getenv("OPENAI_CHAT_MODEL", "gpt-5.4-mini")


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    client = get_openai_client()
    response = client.embeddings.create(
        model=get_embedding_model(),
        input=texts,
    )
    return [item.embedding for item in response.data]


def embed_query(query: str) -> List[float]:
    vectors = embed_texts([query])
    return vectors[0]


def generate_answer(question: str, contexts: List[dict]) -> str:
    client = get_openai_client()
    chat_model = get_chat_model()

    context_block = "\n\n".join(
        [
            f"[Source {i+1} | page {c['page_number']} | chunk {c['chunk_id']}]\n{c['text']}"
            for i, c in enumerate(contexts)
        ]
    )

    system_prompt = (
        "You are a helpful assistant for question answering over a PDF. "
        "Use only the provided context. "
        "If answer is not in context, say: "
        "'I don't know based on this document.'"
    )

    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context:\n{context_block}\n\n"
        "Answer concisely and include source references like (page X)."
    )

    resp = client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or ""