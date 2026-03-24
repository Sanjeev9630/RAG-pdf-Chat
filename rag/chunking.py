from typing import Dict, List


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Dict]:
    """
    Convert page-wise extracted text into overlapping chunks.

    Input pages format:
    [
      {"page_number": 1, "text": "..."},
      ...
    ]

    Output chunks format:
    [
      {
        "chunk_id": "p1_c0",
        "page_number": 1,
        "chunk_index_on_page": 0,
        "text": "..."
      },
      ...
    ]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: List[Dict] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        page_number = page["page_number"]
        text = (page.get("text") or "").strip()

        if not text:
            continue

        start = 0
        local_index = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()

            if piece:
                chunks.append(
                    {
                        "chunk_id": f"p{page_number}_c{local_index}",
                        "page_number": page_number,
                        "chunk_index_on_page": local_index,
                        "text": piece,
                    }
                )

            if end == len(text):
                break

            start += step
            local_index += 1

    return chunks