from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
READING_LIST_DIR = BASE_DIR / "Reading_List"
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
PROCESSED_LOG = DATA_DIR / "processed_ids.json"
OUTPUT_DIR = BASE_DIR / "outputs"
CSV_LOG_PATH = OUTPUT_DIR / "reading_log.csv"
MD_LOG_PATH = OUTPUT_DIR / "digests.md"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
COLLECTION_NAME = "reading_list_papers"

for folder in (READING_LIST_DIR, DATA_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
