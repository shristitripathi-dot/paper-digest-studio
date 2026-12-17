import os
import sys
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

MODEL_CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

TRANSIENT_STATUS_CODES = {429, 500, 503, 504}


def generate_text(prompt: str, models: list[str] | None = None) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in environment or .env file.")

    candidates = models or MODEL_CANDIDATES
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=15000),
    )
    last_error: Exception | None = None

    try:
        for model_name in candidates:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    text = (response.text or "").strip()
                    if text:
                        return text
                except errors.APIError as exc:
                    last_error = exc
                    print(
                        f"[llm] {model_name} attempt {attempt + 1} failed with HTTP {exc.code}",
                        file=sys.stderr,
                    )
                    if exc.code in TRANSIENT_STATUS_CODES:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    raise
                except Exception as exc:
                    last_error = exc
                    print(
                        f"[llm] {model_name} attempt {attempt + 1} error: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    time.sleep(1.0)
                    break
    finally:
        client.close()

    if last_error is not None:
        raise last_error
    raise RuntimeError("All candidate models failed to return text.")
