import json
from pathlib import Path
import time
from watchdog.events import DirCreatedEvent, FileClosedEvent, FileCreatedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from src.config import PROCESSED_LOG, READING_LIST_DIR
from src.digest import build_digest_prompt, build_fallback_digest, parse_llm_json, save_digest_outputs
from src.indexer import index_paper_chunks
from src.parser import compute_file_hash, extract_pdf_pages


def load_processed_hashes() -> set[str]:
    if not PROCESSED_LOG.exists():
        return set()
    try:
        data = json.loads(PROCESSED_LOG.read_text(encoding="utf-8"))
        return set(data.get("hashes", []))
    except (json.JSONDecodeError, OSError):
        return set()


def save_processed_hash(file_hash: str) -> None:
    hashes = sorted(load_processed_hashes() | {file_hash})
    PROCESSED_LOG.write_text(json.dumps({"hashes": hashes}, indent=2), encoding="utf-8")


def _wait_until_file_ready(pdf_path: Path, timeout: float = 10.0) -> bool:
    """Wait until file size stops changing so partial copies are not read prematurely."""
    deadline = time.monotonic() + timeout
    last_size = -1
    stable_ticks = 0

    while time.monotonic() < deadline:
        if not pdf_path.exists():
            time.sleep(0.25)
            continue
        try:
            current_size = pdf_path.stat().st_size
        except OSError:
            time.sleep(0.25)
            continue

        if current_size > 0 and current_size == last_size:
            stable_ticks += 1
            if stable_ticks >= 2:
                return True
        else:
            stable_ticks = 0
            last_size = current_size
        time.sleep(0.25)

    return pdf_path.exists() and pdf_path.stat().st_size > 0


def process_pdf(pdf_path: Path, llm_generate_fn) -> bool:
    """Extract, digest, and index a single PDF if its content hash has not been processed."""
    if not _wait_until_file_ready(pdf_path):
        print(f"[skip] File not ready or empty: {pdf_path.name}")
        return False

    file_hash = compute_file_hash(pdf_path)
    if file_hash in load_processed_hashes():
        print(f"[skip] Already processed: {pdf_path.name}")
        return False

    parsed = extract_pdf_pages(pdf_path)
    if not parsed["full_text"].strip():
        digest_data = build_fallback_digest(parsed["file_name"], "no extractable text found in PDF")
    else:
        prompt = build_digest_prompt(parsed["file_name"], parsed["full_text"])
        try:
            raw_llm_out = llm_generate_fn(prompt)
            digest_data = parse_llm_json(raw_llm_out)
        except Exception as exc:
            digest_data = build_fallback_digest(parsed["file_name"], f"digest error: {exc}")

    save_digest_outputs(parsed["file_name"], file_hash, digest_data)
    chunk_count = index_paper_chunks(pdf_path, file_hash, parsed)
    save_processed_hash(file_hash)

    print(f"[done] {parsed['file_name']} -> {chunk_count} chunks indexed and logged.")
    return True


def scan_reading_list(llm_generate_fn, watch_dir: Path = READING_LIST_DIR) -> int:
    """Process all existing PDFs in Reading_List/ once."""
    processed_count = 0
    for pdf_path in sorted(watch_dir.glob("*.pdf")):
        if process_pdf(pdf_path, llm_generate_fn):
            processed_count += 1
    return processed_count


class PdfDropHandler(FileSystemEventHandler):
    def __init__(self, llm_generate_fn):
        super().__init__()
        self.llm_generate_fn = llm_generate_fn
        self._recent_paths: dict[str, float] = {}

    def _handle_candidate(self, src_path: str) -> None:
        path = Path(src_path)
        if path.suffix.lower() != ".pdf":
            return

        now = time.monotonic()
        last_seen = self._recent_paths.get(str(path), 0.0)
        if now - last_seen < 2.0:
            return
        self._recent_paths[str(path)] = now

        process_pdf(path, self.llm_generate_fn)

    def on_created(self, event: DirCreatedEvent | FileCreatedEvent) -> None:
        if not event.is_directory:
            self._handle_candidate(event.src_path)

    def on_closed(self, event: FileClosedEvent) -> None:
        if not event.is_directory:
            self._handle_candidate(event.src_path)


def watch_reading_list(llm_generate_fn, watch_dir: Path = READING_LIST_DIR) -> None:
    """Scan existing PDFs and then watch Reading_List/ continuously until Ctrl+C."""
    scan_reading_list(llm_generate_fn, watch_dir=watch_dir)
    handler = PdfDropHandler(llm_generate_fn)
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=False)
    print(f"[watching] {watch_dir} (press Ctrl+C to stop)")

    with observer:
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[stopped] Watcher shut down.")
