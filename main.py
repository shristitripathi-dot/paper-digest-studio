import argparse
from pathlib import Path
import re
from src.chat import (
    build_citation_prompt,
    list_indexed_papers,
    retrieve_chunks,
    retrieve_for_comparison,
)
from src.config import READING_LIST_DIR
from src.llm import generate_text
from src.watcher import scan_reading_list, watch_reading_list


def cmd_scan() -> None:
    count = scan_reading_list(generate_text, watch_dir=READING_LIST_DIR)
    print(f"Scan complete. Processed {count} new PDF(s).")


def cmd_watch() -> None:
    watch_reading_list(generate_text, watch_dir=READING_LIST_DIR)


def cmd_papers() -> None:
    papers = list_indexed_papers()
    if not papers:
        print("No papers indexed yet.")
        return
    for idx, p in enumerate(papers, start=1):
        print(f"{idx}. {p['title']} ({p['file_name']})")


def _detect_comparison_files(question: str) -> list[str]:
    """Match indexed paper filenames or title words when a user asks to compare papers."""
    papers = list_indexed_papers()
    if len(papers) < 2:
        return []

    q_lower = question.lower()
    matched_files: list[str] = []

    for paper in papers:
        fname = paper["file_name"]
        stem_tokens = [
            tok.lower()
            for tok in re.split(r"[_\-\s]+", Path(fname).stem)
            if len(tok) >= 4 and tok.lower() not in {"paper", "pdf", "draft", "final", "v1", "v2"}
        ]
        if fname.lower() in q_lower or any(tok in q_lower for tok in stem_tokens):
            if fname not in matched_files:
                matched_files.append(fname)

    if len(matched_files) >= 2:
        return matched_files

    has_compare_cue = bool(
        re.search(r"\b(compare|comparing|comparison|vs\.?|versus|contrast|difference between)\b", q_lower)
    )
    if has_compare_cue and len(papers) == 2:
        return [p["file_name"] for p in papers]

    return matched_files


def cmd_ask(question: str, compare_files: list[str] | None = None, top_k: int = 5) -> None:
    target_files = compare_files or _detect_comparison_files(question)

    if target_files and len(target_files) >= 2:
        chunks = retrieve_for_comparison(question=question, file_names=target_files, k_per_paper=top_k)
    elif target_files and len(target_files) == 1:
        chunks = retrieve_chunks(question=question, n_results=top_k, file_name=target_files[0])
    else:
        chunks = retrieve_chunks(question=question, n_results=top_k)

    prompt = build_citation_prompt(question=question, chunks=chunks)
    answer = generate_text(prompt)
    print("\n" + answer + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research Paper Digest Builder + Citation Chat")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("scan", help="Process all existing PDFs in Reading_List/")
    subparsers.add_parser("watch", help="Watch Reading_List/ continuously for new PDFs")
    subparsers.add_parser("papers", help="List indexed papers in ChromaDB")

    ask_parser = subparsers.add_parser("ask", help="Ask a question with citations across indexed papers")
    ask_parser.add_argument("question", help="Question to ask about your saved papers")
    ask_parser.add_argument(
        "--compare",
        nargs="+",
        metavar="FILE_NAME",
        help="Optionally restrict or balance retrieval across specific file names",
    )
    ask_parser.add_argument("--k", type=int, default=5, help="Chunks to retrieve (or per paper when comparing)")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "scan":
        cmd_scan()
    elif args.command == "watch":
        cmd_watch()
    elif args.command == "papers":
        cmd_papers()
    elif args.command == "ask":
        cmd_ask(question=args.question, compare_files=args.compare, top_k=args.k)


if __name__ == "__main__":
    main()
