import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """
    L2 normalize vectors so inner product behaves like cosine similarity.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def build_and_save_index(
    doc_dir: Path,
    embeddings: List[List[float]],
    chunks: List[Dict],
) -> Dict:
    if not embeddings:
        raise ValueError("No embeddings to index")

    if len(embeddings) != len(chunks):
        raise ValueError("Embeddings count and chunks count mismatch")

    vectors = np.array(embeddings, dtype=np.float32)
    vectors = _normalize(vectors)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    index_path = doc_dir / "index.faiss"
    meta_path = doc_dir / "meta.json"

    faiss.write_index(index, str(index_path))

    meta_payload = {
        "dimension": dim,
        "index_type": "IndexFlatIP",
        "total_vectors": len(chunks),
        "chunks": chunks,
    }
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "index_path": str(index_path),
        "meta_path": str(meta_path),
        "dimension": dim,
        "total_vectors": len(chunks),
    }


def load_index_and_meta(doc_dir: Path) -> Tuple[faiss.Index, Dict]:
    index_path = doc_dir / "index.faiss"
    meta_path = doc_dir / "meta.json"

    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Index or metadata not found for this document")

    index = faiss.read_index(str(index_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return index, meta


def search_index(
    index: faiss.Index,
    meta: Dict,
    query_embedding: List[float],
    top_k: int = 5,
) -> List[Dict]:
    if top_k <= 0:
        return []
    q = np.array([query_embedding], dtype=np.float32)
    q = _normalize(q)
    scores, indices = index.search(q, top_k)
    chunks = meta.get("chunks", [])
    results: List[Dict] = []
    for rank, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        if idx >= len(chunks):
            continue
        chunk = chunks[idx]
        results.append(
            {
                "rank": rank + 1,
                "score": float(scores[0][rank]),
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "text": chunk["text"],
            }
        )
    return results    