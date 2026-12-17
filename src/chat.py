from src.indexer import get_collection


def list_indexed_papers() -> list[dict]:
    """Return unique papers currently stored in ChromaDB."""
    collection = get_collection()
    data = collection.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in data.get("metadatas") or []:
        fname = meta.get("file_name")
        if fname and fname not in seen:
            seen[fname] = {
                "file_name": fname,
                "title": meta.get("title", fname),
            }
    return sorted(seen.values(), key=lambda x: x["file_name"])


def retrieve_chunks(
    question: str,
    n_results: int = 5,
    file_name: str | None = None,
) -> list[dict]:
    """Query ChromaDB and return chunks with file_name and page metadata."""
    collection = get_collection()
    where_filter = {"file_name": {"$eq": file_name}} if file_name else None

    kwargs = {
        "query_texts": [question],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        kwargs["where"] = where_filter

    res = collection.query(**kwargs)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        hits.append({
            "file_name": meta.get("file_name", "unknown.pdf"),
            "title": meta.get("title", "Untitled"),
            "page": meta.get("page", "?"),
            "text": doc,
            "distance": dist,
        })
    return hits


def retrieve_for_comparison(question: str, file_names: list[str], k_per_paper: int = 4) -> list[dict]:
    """Retrieve chunks per paper so neither document is starved in a comparison."""
    combined: list[dict] = []
    for fname in file_names:
        combined.extend(retrieve_chunks(question=question, n_results=k_per_paper, file_name=fname))
    return combined


def build_citation_prompt(question: str, chunks: list[dict]) -> str:
    """Build a strict context prompt requiring [file_name, p. X] citations."""
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Source {i} | file: {c['file_name']} | page: {c['page']} | title: {c['title']}]\n{c['text']}"
        )

    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "No matching excerpts retrieved."

    return f"""Answer the user's question using ONLY the provided paper excerpts.
Rules:
1. Cite every factual claim inline using the exact format [file_name, p. PAGE], e.g., [paper1.pdf, p. 4].
2. If the excerpts do not contain enough evidence for a part of the answer, state what is missing instead of guessing.
3. When comparing papers, explicitly separate claims by paper file name.

Question:
{question}

Retrieved Excerpts:
{context_text}
"""
