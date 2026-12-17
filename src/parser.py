import hashlib
from pathlib import Path
import re
import pymupdf

SECTION_PATTERNS = [
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?abstract\s*$", re.IGNORECASE), "Abstract"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(introduction|background)\s*$", re.IGNORECASE), "Introduction"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(related work|literature review)\s*$", re.IGNORECASE), "Related Work"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(method|methods|methodology|approach|architecture)\s*$", re.IGNORECASE), "Methodology"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(experiments?|evaluation|setup)\s*$", re.IGNORECASE), "Experiments"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(results?|findings|analysis)\s*$", re.IGNORECASE), "Results"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(discussion|limitations?|ablation)\s*$", re.IGNORECASE), "Discussion & Limitations"),
    (re.compile(r"^\s*(\d+(\.\d+)*\s+)?(conclusions?|summary|future work)\s*$", re.IGNORECASE), "Conclusion"),
]


def _detect_section_in_text(text: str, current_section: str) -> str:
    section = current_section
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or len(line) > 80:
            continue
        for pattern, label in SECTION_PATTERNS:
            if pattern.match(line):
                section = label
                break
    return section


def compute_file_hash(pdf_path: Path) -> str:
    hasher = hashlib.sha256()
    with pdf_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def extract_pdf_pages(pdf_path: Path) -> dict:
    doc = pymupdf.open(str(pdf_path))
    pages = []
    full_markdown_parts = []
    current_section = "General"

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_num = page_index + 1
        md_text = page.get_text("text").strip()
        current_section = _detect_section_in_text(md_text, current_section)
        pages.append({
            "page": page_num,
            "section": current_section,
            "text": md_text,
        })
        full_markdown_parts.append(f"--- Page {page_num} ({current_section}) ---\n{md_text}")

    full_md = doc.to_markdown() if hasattr(doc, "to_markdown") else "\n\n".join(full_markdown_parts)
    title = doc.metadata.get("title") or pdf_path.stem.replace("_", " ").title()
    doc.close()

    return {
        "file_name": pdf_path.name,
        "title": title.strip(),
        "page_count": len(pages),
        "pages": pages,
        "full_text": full_md,
    }
