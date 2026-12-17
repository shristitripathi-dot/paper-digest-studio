import csv
from datetime import datetime, timezone
import json
import re
from pathlib import Path
from src.config import CSV_LOG_PATH, MD_LOG_PATH

DIGEST_PROMPT_TEMPLATE = """You are a precise research assistant. Analyze the paper below and return ONLY valid JSON with these exact keys:
{{
  "title": "paper title",
  "summary_bullets": ["bullet 1", "bullet 2", "bullet 3"],
  "key_takeaways": ["takeaway 1", "takeaway 2", "takeaway 3"],
  "topic_tags": ["tag1", "tag2", "tag3"]
}}

Rules:
- summary_bullets must have exactly 3 concise bullets covering problem, method, and main finding.
- key_takeaways should highlight practical insights, limitations, or metrics.
- topic_tags should be 3 to 6 short lowercase tags.
- Base everything strictly on the provided text.

Paper file: {file_name}
Text:
{text}
"""


def build_digest_prompt(file_name: str, text: str, max_chars: int = 24000) -> str:
    clipped = text[:max_chars]
    return DIGEST_PROMPT_TEMPLATE.format(file_name=file_name, text=clipped)


def parse_llm_json(raw_response: str) -> dict:
    """Parse JSON safely, stripping markdown fences or extracting the outer JSON object."""
    cleaned = (raw_response or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.startswith("```")).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("LLM response did not contain a valid JSON object.")


def build_fallback_digest(file_name: str, reason: str) -> dict:
    """Return a safe fallback digest record when text is missing or JSON parsing fails."""
    return {
        "title": Path(file_name).stem.replace("_", " ").title(),
        "summary_bullets": [
            f"Automated digest fallback triggered ({reason}).",
            "Inspect the source PDF manually for full problem and method details.",
            "Re-run after verifying text extraction or prompt output.",
        ],
        "key_takeaways": [f"Fallback logged for {file_name}: {reason}"],
        "topic_tags": ["needs-review", "digest-fallback"],
    }


def save_digest_outputs(file_name: str, file_hash: str, digest: dict) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    title = digest.get("title") or file_name
    bullets = digest.get("summary_bullets") or []
    takeaways = digest.get("key_takeaways") or []
    tags = digest.get("topic_tags") or []

    write_header = not CSV_LOG_PATH.exists()
    with CSV_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp_utc",
                "file_name",
                "file_hash",
                "title",
                "summary_bullets",
                "key_takeaways",
                "topic_tags",
            ])
        writer.writerow([
            timestamp,
            file_name,
            file_hash[:12],
            title,
            " | ".join(str(b) for b in bullets),
            " | ".join(str(k) for k in takeaways),
            ", ".join(str(t) for t in tags),
        ])

    md_entry = [
        f"## {title}",
        f"- **File:** `{file_name}` (`{file_hash[:12]}`)",
        f"- **Logged:** {timestamp}",
        f"- **Tags:** {', '.join(f'`{t}`' for t in tags)}",
        "### 3-Bullet Summary",
        *[f"- {b}" for b in bullets],
        "### Key Takeaways",
        *[f"- {k}" for k in takeaways],
        "\n---\n",
    ]
    with MD_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(md_entry))
