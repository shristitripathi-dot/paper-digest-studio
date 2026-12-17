from pathlib import Path
import chromadb
from src.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME


def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split page texts into overlapping character windows while preserving page and section metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)

    for page_item in pages:
        page_num = page_item["page"]
        section_name = page_item.get("section", "General")
        text = (page_item.get("text") or "").strip()
        if not text:
            continue

        start = 0
        chunk_idx = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append({
                    "page": page_num,
                    "section": section_name,
                    "chunk_index": chunk_idx,
                    "text": piece,
                })
                chunk_idx += 1
            start += step

    return chunks


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def index_paper_chunks(pdf_path: Path, file_hash: str, parsed_doc: dict) -> int:
    """Upsert paper chunks with citation and section metadata into the local ChromaDB collection."""
    collection = get_collection()
    chunks = chunk_pages(parsed_doc["pages"])
    if not chunks:
        return 0

    ids = []
    documents = []
    metadatas = []

    for c in chunks:
        chunk_id = f"{file_hash[:16]}_p{c['page']}_c{c['chunk_index']}"
        ids.append(chunk_id)
        documents.append(c["text"])
        metadatas.append({
            "file_name": parsed_doc["file_name"],
            "file_hash": file_hash,
            "title": parsed_doc["title"],
            "page": c["page"],
            "section": c["section"],
            "chunk_index": c["chunk_index"],
        })

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(chunks)
