import json
from pathlib import Path
import re

from main import _detect_comparison_files
from src.chat import build_citation_prompt, retrieve_chunks, retrieve_for_comparison
from src.llm import generate_text

SAMPLE_TESTS = [
    {
        "question": "What is the main problem and what evaluation metrics or findings are reported?",
        "expected_files": [],  # e.g. ["paper1.pdf"]
        "expected_pages": [],  # e.g. [1, 4]
    },
]


def load_test_cases(path: Path = Path("eval_cases.json")) -> list[dict]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    return SAMPLE_TESTS


def has_page_citation(answer: str) -> bool:
    return bool(re.search(r"\[[^\]]+,\s*p\.?\s*\d+\]", answer, flags=re.IGNORECASE))


def run_evaluation(cases: list[dict], top_k: int = 5) -> None:
    total = len(cases)
    retrieval_hits = 0
    citation_passes = 0

    for idx, case in enumerate(cases, start=1):
        question = case["question"]
        expected_files = [f.lower() for f in case.get("expected_files", [])]
        expected_pages = set(case.get("expected_pages", []))

        target_files = _detect_comparison_files(question)
        if len(target_files) >= 2:
            chunks = retrieve_for_comparison(question=question, file_names=target_files, k_per_paper=top_k)
        elif len(target_files) == 1:
            chunks = retrieve_chunks(question=question, n_results=top_k, file_name=target_files[0])
        else:
            chunks = retrieve_chunks(question=question, n_results=top_k)

        prompt = build_citation_prompt(question=question, chunks=chunks)
        answer = generate_text(prompt)

        retrieved_files = {c["file_name"].lower() for c in chunks}
        retrieved_pages = {c["page"] for c in chunks}

        file_ok = True if not expected_files else any(ef in retrieved_files for ef in expected_files)
        page_ok = True if not expected_pages else bool(expected_pages & retrieved_pages)
        ret_ok = bool(chunks) and file_ok and page_ok

        cited_ok = has_page_citation(answer) and (
            True if not expected_files else any(ef in answer.lower() for ef in expected_files)
        )

        if ret_ok:
            retrieval_hits += 1
        if cited_ok:
            citation_passes += 1

        print(f"Case {idx}/{total}: retrieval={'PASS' if ret_ok else 'FAIL'} | citations={'PASS' if cited_ok else 'FAIL'}")
        print(f"  Q: {question}")
        print(f"  Retrieved sources: {[(c['file_name'], c['page']) for c in chunks]}")

    print("\n--- Summary ---")
    print(f"Retrieval pass rate: {retrieval_hits}/{total}")
    print(f"Citation pass rate:  {citation_passes}/{total}")


if __name__ == "__main__":
    run_evaluation(load_test_cases())
