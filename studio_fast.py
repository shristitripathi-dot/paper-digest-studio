"""Paper Digest Studio: Streamlit UI for paper_digest_rag. Place next to main.py."""
import contextlib
import csv
import html
import io
import json
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import os
import sys

import pandas as pd
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from main import _detect_comparison_files
from src.chat import (
    build_citation_prompt,
    list_indexed_papers,
    retrieve_chunks,
    retrieve_for_comparison,
)
from src.config import CSV_LOG_PATH, DATA_DIR, READING_LIST_DIR
from src.indexer import get_collection
from src.llm import MODEL_CANDIDATES, generate_text
from src.digest import build_digest_prompt, parse_llm_json
from src.indexer import index_paper_chunks
from src.parser import compute_file_hash
from src.watcher import load_processed_hashes, save_processed_hash

SUMMARIES_FILE = DATA_DIR / "ui_summaries.json"
# field -> (source, arXiv category filter or Europe PMC topic)
FIELDS = {
    "Computer Science & AI": ("arxiv", "cat:cs.*"),
    "Physics": ("arxiv", "(cat:physics.* OR cat:quant-ph OR cat:cond-mat.* OR cat:hep-th)"),
    "Astronomy & Space": ("arxiv", "cat:astro-ph.*"),
    "Mathematics": ("arxiv", "cat:math.*"),
    "Statistics & Data Science": ("arxiv", "cat:stat.*"),
    "Electrical Engineering": ("arxiv", "cat:eess.*"),
    "Economics": ("arxiv", "cat:econ.*"),
    "Finance": ("arxiv", "cat:q-fin.*"),
    "Medicine & Health": ("pmc", ""),
    "Biology": ("pmc", ""),
    "Chemistry & Pharmacy": ("pmc", ""),
    "Psychology & Neuroscience": ("pmc", ""),
    "Environment & Agriculture": ("pmc", ""),
}
QUERY_LOG = DATA_DIR / "ui_queries.jsonl"

st.set_page_config(page_title="Paper Digest Studio", page_icon="📚", layout="wide")
st.markdown("""
<style>
.stApp {background: #f5faf6; color: #1f3a29;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1100px; padding-top: 3.5rem;}
[data-testid="stSidebar"] {background: #e6f2e8; border-right: 1px solid #d3e6d7;}
.st-key-nav [role="radiogroup"] {gap: 6px; width: 100%;}
.st-key-nav, .st-key-nav > div, .st-key-nav [role="radiogroup"] label {width: 100% !important;}
.st-key-nav [role="radiogroup"] label {padding: 10px 14px; border-radius: 12px; margin: 0; transition: background .2s;}
.st-key-nav [role="radiogroup"] label > div:first-child:not(:only-child) {display: none;}
.st-key-nav [role="radiogroup"] label:hover {background: #d6eadb;}
.st-key-nav [role="radiogroup"] label:has(input:checked) {background: #3f9b5f;}
.st-key-nav [role="radiogroup"] label:has(input:checked) * {color: white !important;}
.head {padding: 4px 0 18px; margin-bottom: 18px; border-bottom: 1px solid #dcebdf;}
.head h1 {color: #173f27; font-size: 1.9rem; letter-spacing: -.02em; margin: 0; padding: 0;}
.head p {color: #5b7a66; margin: 6px 0 0;}
[data-testid="stMetric"], [data-testid="stChatMessage"], [data-testid="stExpander"] details, [data-testid="stForm"] {
  background: #ffffff; border: 1px solid #dcebdf; border-radius: 16px;
  box-shadow: 0 2px 10px rgba(23, 63, 39, .045);}
[data-testid="stMetric"] {padding: 14px 18px;}
[data-testid="stFileUploaderDropzone"] {background: #ffffff; border: 1.5px dashed #9fcdab; border-radius: 16px; padding: 26px;}
.stButton button, .stDownloadButton button, .stFormSubmitButton button, .stLinkButton a {
  border-radius: 12px; transition: transform .15s, box-shadow .15s;}
.stButton button:hover, .stFormSubmitButton button:hover {transform: translateY(-1px); box-shadow: 0 5px 14px rgba(63,155,95,.18);}
</style>
""", unsafe_allow_html=True)


SPLASH = """
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {display: none;}
.lab {position: fixed; inset: 0; overflow: hidden; pointer-events: none;}
.lab span {position: absolute; opacity: .75; white-space: nowrap;}
.fly {font-size: 46px; left: -90px; animation: fly linear infinite;}
@keyframes fly {
  0% {transform: translate(0,0) rotate(-15deg);}
  50% {transform: translate(55vw,-70px) rotate(15deg);}
  100% {transform: translate(110vw,20px) rotate(-10deg);}}
.eq {font: 600 19px monospace; color: #2f7d4b; left: -340px; animation: slide linear infinite;}
@keyframes slide {to {transform: translateX(calc(100vw + 380px));}}
.bob {font-size: 50px; animation: bob ease-in-out infinite alternate;}
@keyframes bob {to {transform: translateY(-38px) rotate(20deg);}}
.intro {text-align: center; margin-top: 17vh;}
.intro h1 {color: #173f27; font-size: 3rem; margin: 0;}
.intro p {color: #2f5c3f; font-size: 1.2rem; margin: 10px 0 26px;}
.st-key-play {align-items: center;}
.st-key-play button {width: 126px; height: 126px; border-radius: 50%; border: none;
  background: #3f9b5f; color: white; animation: pulse 1.8s infinite;}
.st-key-play button p {font-size: 52px; line-height: 1;}
.st-key-play button:hover {background: #2f7d4b; color: white;}
@keyframes pulse {
  0% {box-shadow: 0 0 0 0 rgba(63,155,95,.55);}
  100% {box-shadow: 0 0 0 38px rgba(63,155,95,0);}}
@media (prefers-reduced-motion: reduce) {.lab span, .st-key-play button {animation: none;}}
</style>
<div class="lab">
  <span class="fly" style="top:10%;animation-duration:15s">📄</span>
  <span class="fly" style="top:44%;animation-duration:21s;animation-delay:-8s">📑</span>
  <span class="fly" style="top:78%;animation-duration:18s;animation-delay:-13s">📝</span>
  <span class="eq" style="top:19%;animation-duration:24s;animation-delay:-5s">2H₂ + O₂ → 2H₂O</span>
  <span class="eq" style="top:35%;animation-duration:30s;animation-delay:-21s">E = mc²</span>
  <span class="eq" style="top:68%;animation-duration:27s;animation-delay:-11s">6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂</span>
  <span class="eq" style="top:90%;animation-duration:33s;animation-delay:-26s">CH₄ + 2O₂ → CO₂ + 2H₂O</span>
  <span class="bob" style="top:22%;left:13%;animation-duration:3s">🔬</span>
  <span class="bob" style="top:27%;left:83%;animation-duration:4s">🧬</span>
  <span class="bob" style="top:58%;left:17%;animation-duration:3.6s">🧪</span>
  <span class="bob" style="top:56%;left:80%;animation-duration:2.8s">⚛️</span>
</div>
<div class="intro"><h1>Paper Digest Studio</h1><p>Explore research from any field</p></div>
"""


def launch_html() -> str:
    items = [("📄", 12, 18), ("🔬", 27, 68), ("🧬", 79, 17), ("🧪", 14, 49), ("⚛️", 86, 53),
             ("📑", 68, 77), ("📝", 42, 12), ("📊", 57, 87), ("💡", 91, 82), ("🔭", 7, 84)]
    eqs = [("2H₂ + O₂ → 2H₂O", 56, 8), ("E = mc²", 29, 33), ("CH₄ + 2O₂ → CO₂ + 2H₂O", 68, 34)]
    spans = "".join(
        f'<span class="pop {kind}" style="left:{x}%;top:{y}%;animation-delay:{i * .045:.2f}s">{t}</span>'
        for i, (kind, (t, x, y)) in enumerate(
            [("ico", v) for v in items] + [("txt", v) for v in eqs]))
    return """<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
.st-key-play {display: none !important;}
.stage {position: fixed; inset: 0; overflow: hidden; pointer-events: none;}
.pop {position: absolute; white-space: nowrap; opacity: 0;
  animation: pop 2.3s cubic-bezier(.3,.7,.3,1) forwards;}
.ico {font-size: 54px; filter: drop-shadow(0 10px 10px rgba(23,63,39,.18));}
.txt {font: 600 19px monospace; color: #2f7d4b;}
@keyframes pop {
  0% {opacity: 0; transform: translateY(40px) scale(.2);}
  18% {opacity: 1; transform: translateY(-90px) scale(1.35);}
  34% {transform: translateY(18px) scale(1.15,.8);}
  50% {transform: translateY(-48px) scale(.95,1.12);}
  65% {transform: translateY(10px) scale(1.07,.92);}
  78% {opacity: 1; transform: translateY(-18px) scale(1);}
  100% {opacity: 0; transform: translateY(-140px) scale(.6);}}
.ring {position: absolute; left: 50%; top: 42%; width: 120px; height: 120px; margin: -60px;
  border-radius: 50%; border: 3px solid #3f9b5f; opacity: 0; animation: ring 1.5s ease-out forwards;}
@keyframes ring {0% {opacity: .8; transform: scale(.4);} 100% {opacity: 0; transform: scale(9);}}
.core {position: absolute; left: 50%; top: 42%; transform: translate(-50%,-50%); text-align: center;}
.atom {font-size: 96px; animation: spin 1.2s ease-in-out infinite;}
@keyframes spin {50% {transform: rotate(180deg) scale(1.22);} 100% {transform: rotate(360deg);}}
.core p {color: #173f27; font-size: 1.3rem; font-weight: 600; margin: 14px 0; white-space: nowrap;}
.bar {width: 260px; height: 8px; margin: auto; border-radius: 9px; background: #cfe6d4; overflow: hidden;}
.bar i {display: block; height: 100%; background: linear-gradient(90deg, #7fc392, #2f7d4b);
  transform-origin: left; animation: load 2.2s ease-in-out forwards;}
@keyframes load {from {transform: scaleX(0);}}
@media (prefers-reduced-motion: reduce) {.pop, .ring, .atom {animation: none; opacity: 1;}}
</style>
<div class="stage">""" + spans + """
<div class="ring"></div><div class="ring" style="animation-delay:.3s"></div>
<div class="ring" style="animation-delay:.6s"></div>
<div class="core"><div class="atom">🔬</div><p>Preparing your research lab...</p>
<div class="bar"><i></i></div></div></div>"""


def start_launch() -> None:
    st.session_state.launching = True


if not st.session_state.get("entered"):
    screen = st.empty()
    if st.session_state.get("launching"):
        screen.markdown(launch_html(), unsafe_allow_html=True)
        time.sleep(2.4)
        st.session_state.entered = True
        st.rerun()
    with screen.container():
        st.markdown(SPLASH, unsafe_allow_html=True)
        with st.container(key="play"):
            st.button("▶", on_click=start_launch, help="Start")
    st.stop()


@st.cache_resource
def shared() -> dict:
    return {"lock": threading.Lock(), "busy": set(), "errors": {}, "model": None}


def load_summaries() -> dict:
    """Summaries by file name: older ones from reading_log.csv (any column layout), newer from JSON."""
    out = {}
    if CSV_LOG_PATH.exists():
        with CSV_LOG_PATH.open(encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.reader(f):
                i = next((n for n, v in enumerate(row) if v.strip().lower().endswith(".pdf")), None)
                if i is None:
                    continue
                rest = row[i + 1:]
                if rest and re.fullmatch(r"[0-9a-f]{12,64}", rest[0]):
                    rest = rest[1:]
                rest += [""] * 3
                out[row[i].strip()] = {"title": rest[0], "summary_bullets": rest[1].split(" | "),
                                       "key_takeaways": rest[2].split(" | ")}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        out.update(json.loads(SUMMARIES_FILE.read_text(encoding="utf-8")))
    return out


def _summarise(name: str, text: str, state: dict) -> None:
    try:
        digest = parse_llm_json(ask_model(build_digest_prompt(name, text), state))
        with state["lock"]:
            data = {}
            with contextlib.suppress(OSError, json.JSONDecodeError):
                data = json.loads(SUMMARIES_FILE.read_text(encoding="utf-8"))
            data[name] = digest
            SUMMARIES_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:
        state["errors"][name] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        state["busy"].discard(name)


def start_summary(name: str) -> None:
    state = shared()
    if name in state["busy"]:
        return
    with pymupdf.open(READING_LIST_DIR / name) as doc:
        text = "\n".join(p.get_text("text") for p in doc)
    state["errors"].pop(name, None)
    state["busy"].add(name)
    threading.Thread(target=_summarise, args=(name, text, state), daemon=True).start()


@st.cache_data(show_spinner=False)
def get_papers() -> list[dict]:
    return list_indexed_papers()


def http_get(url: str, max_mb: int = 50) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PaperDigestStudio/1.0"})
    with urllib.request.urlopen(req, timeout=30) as res:
        data = res.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise ValueError(f"File is larger than {max_mb} MB")
    return data


@st.cache_data(ttl=600, show_spinner=False)
def search_papers(field: str, topic: str) -> list[dict]:
    source, category = FIELDS[field]
    words = re.findall(r"\w+", topic)
    if not words:
        return []
    out = []
    if source == "arxiv":
        query = " AND ".join([category, *(f"all:{w}" for w in words)])
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": query, "max_results": 10, "sortBy": "relevance"})
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for e in ET.fromstring(http_get(url)).findall("a:entry", ns):
            link = (e.findtext("a:id", "", ns)).replace("http://", "https://")
            if "/abs/" not in link:
                continue
            out.append({
                "title": " ".join(e.findtext("a:title", "", ns).split()),
                "authors": ", ".join(a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:4]),
                "year": e.findtext("a:published", "", ns)[:4],
                "abstract": " ".join(e.findtext("a:summary", "", ns).split()),
                "page": link, "pdf": link.replace("/abs/", "/pdf/"),
            })
    else:
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": f"({' '.join(words)}) AND OPEN_ACCESS:y AND HAS_PDF:y",
             "format": "json", "resultType": "core", "pageSize": 10})
        for r in json.loads(http_get(url)).get("resultList", {}).get("result", []):
            pmcid = r.get("pmcid")
            if not pmcid:
                continue
            out.append({
                "title": r.get("title", "Untitled"), "authors": r.get("authorString", ""),
                "year": r.get("pubYear", ""),
                "abstract": re.sub(r"<[^>]+>", "", r.get("abstractText", "")),
                "page": f"https://europepmc.org/article/PMC/{pmcid}",
                "pdf": f"https://europepmc.org/articles/{pmcid}?pdf=render",
            })
    return out


def file_name_for(title: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:70] or "paper"
    return stem + ".pdf"


def add_paper(name: str, data: bytes) -> tuple[bool, str]:
    """Index right away; the Gemini summary is written afterwards in the background."""
    if not data.lstrip()[:5].startswith(b"%PDF"):
        return False, "That link didn't return a PDF. Open the paper page, download it and upload it in Library."
    dest = READING_LIST_DIR / Path(name).name
    if dest.exists() and dest.read_bytes() != data:
        return False, f"A different file called {dest.name} is already saved. Rename your PDF and try again."
    created = not dest.exists()
    if created:
        dest.write_bytes(data)
    try:
        file_hash = compute_file_hash(dest)
        if file_hash in load_processed_hashes() and dest.name in {p["file_name"] for p in get_papers()}:
            return False, f"{dest.name} is already in your library."
        with pymupdf.open(dest) as doc:
            pages = [{"page": n, "text": p.get_text("text").strip()} for n, p in enumerate(doc, 1)]
            title = (doc.metadata.get("title") or dest.stem.replace("_", " ")).strip()
        count = index_paper_chunks(dest, file_hash, {"file_name": dest.name, "title": title, "pages": pages})
        if not count:
            raise ValueError("No readable text found. This may be a scanned PDF.")
        save_processed_hash(file_hash)
    except Exception as exc:
        if created:
            dest.unlink(missing_ok=True)
        return False, f"Couldn't add it: {type(exc).__name__}: {exc}"
    get_papers.clear()
    start_summary(dest.name)
    return True, f"Added {dest.name}. It's in your Library and ready for Chat. The summary will appear in a moment."


STYLES = {
    "Simple": "Explain for a beginner. Short sentences, no unexplained jargon, one everyday example. About 300 words.",
    "Detailed": "Explain thoroughly with headings: Problem, Method (step by step), Results with numbers, Limitations, Key takeaways.",
    "Exam notes": "Write revision notes: key terms with definitions, main points as bullets, a results table if there are numbers, then 5 likely viva questions with short answers.",
}
MAX_PAPER_CHARS = 250_000


def is_junk(text: str) -> bool:
    """Bibliographies, figure token dumps and page-number scraps are useless as evidence."""
    t = text.strip()
    if len(t) < 120 or t.count("<pad>") >= 3:
        return True
    refs = len(re.findall(r"arXiv preprint|In Proceedings|In Advances in|International Conference|\[\d+\]\s+[A-ZŁ]", t))
    return refs >= 3


def ask_model(prompt: str, state: dict | None = None, on_text=None, fast: bool = False) -> str:
    """Try each model (twice over if Google is busy). With on_text, the answer is streamed as it is written."""
    state = state or shared()
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY in environment or .env file.")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=45_000 if fast else 90_000))
    last: Exception = RuntimeError("All models returned an empty answer.")
    try:
        for round_no in range(2):
            if fast:
                models = sorted(MODEL_CANDIDATES, key=lambda m: "lite" not in m)
            else:
                models = sorted(MODEL_CANDIDATES, key=lambda m: m != state["model"])
            for model in models:
                text = ""
                try:
                    if on_text:
                        for part in client.models.generate_content_stream(model=model, contents=prompt):
                            text += part.text or ""
                            if text:
                                on_text(text)
                    else:
                        text = client.models.generate_content(model=model, contents=prompt).text or ""
                    if text.strip():
                        state["model"] = model
                        return text.strip()
                except Exception as exc:
                    last = exc
                    if on_text:
                        on_text("")
                    print(f"[llm] {model} failed: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
            if round_no == 0:
                time.sleep(1.5)
    finally:
        client.close()
    raise last


def whole_paper_chunks(files: list[str]) -> list[dict]:
    out, budget = [], MAX_PAPER_CHARS // len(files)
    for name in files:
        used = 0
        with pymupdf.open(READING_LIST_DIR / name) as doc:
            for n, pg in enumerate(doc, 1):
                text = pg.get_text("text").strip()
                if not text or used + len(text) > budget:
                    continue
                used += len(text)
                out.append({"file_name": name, "title": name, "page": n, "text": text})
    return out


@st.cache_data(show_spinner=False)
def page_image(name: str, page: int):
    try:
        with pymupdf.open(READING_LIST_DIR / name) as doc:
            if 1 <= page <= len(doc):
                return doc[page - 1].get_pixmap(dpi=110).tobytes("png")
    except Exception:
        pass
    return None


def cited_pages(answer: str, chunks: list[dict]) -> list[tuple]:
    known = {c["file_name"] for c in chunks}
    found = []
    for name, nums in re.findall(r"\[([^\[\],]+\.pdf),\s*pp?\.?\s*([\d,\s\-–]+)\]", answer, re.I):
        for num in re.findall(r"\d+", nums):
            item = (name.strip(), int(num))
            if item[0] in known and item not in found:
                found.append(item)
    return found[:6]


MAPS_FILE = DATA_DIR / "ui_mindmaps.json"
MIND_TASK = """Turn this paper into a mind map. Return ONLY valid JSON, no citations outside the JSON, in this shape:
{"topic": "paper topic in at most 6 words",
 "branches": [{"name": "Problem", "points": [{"text": "at most 10 words", "page": 1}]}]}
Use exactly these 5 branches in order: Problem, Method, Results, Limitations, Future work.
Give 2 to 4 points per branch, in simple words, each with the page it comes from. Use only the excerpts."""


def load_maps() -> dict:
    with contextlib.suppress(OSError, json.JSONDecodeError):
        return json.loads(MAPS_FILE.read_text(encoding="utf-8"))
    return {}


def make_map(name: str) -> None:
    chunks = whole_paper_chunks([name])
    if not chunks:
        raise ValueError("No readable text found. This may be a scanned PDF.")
    data = parse_llm_json(ask_model(build_citation_prompt(question=MIND_TASK, chunks=chunks)))
    if not isinstance(data.get("branches"), list) or not data["branches"]:
        raise ValueError("Gemini didn't return a usable map. Try again.")
    maps = load_maps()
    maps[name] = data
    MAPS_FILE.write_text(json.dumps(maps, indent=2), encoding="utf-8")


def map_dot(data: dict) -> str:
    def label(text, width):
        import textwrap
        lines = textwrap.wrap(str(text), width) or [" "]
        return "\\n".join(x.replace("\\", "/").replace('"', "'") for x in lines)

    colors = [("#2f7d4b", "#e3f2e6"), ("#2b7a78", "#def0ef"), ("#5b8c2a", "#ebf3dc"),
              ("#a0721b", "#f7eed9"), ("#4a6fa5", "#e4ebf6")]
    out = ['digraph G {rankdir=LR; bgcolor=transparent; nodesep=0.22; ranksep=0.7;',
           'node [shape=box style="rounded,filled" fontname="Helvetica" margin="0.16,0.09"];',
           'edge [arrowhead=none penwidth=1.6];',
           f'root [label="{label(data.get("topic", "Paper"), 18)}" fillcolor="#173f27" color="#173f27" fontcolor=white fontsize=17];']
    for i, b in enumerate(data["branches"][:6]):
        strong, soft = colors[i % len(colors)]
        out.append(f'b{i} [label="{label(b.get("name", ""), 16)}" fillcolor="{strong}" color="{strong}" fontcolor=white fontsize=14];')
        out.append(f'root -> b{i} [color="{strong}"];')
        for j, p in enumerate((b.get("points") or [])[:4]):
            text = label(p.get("text", ""), 38)
            if p.get("page"):
                text += f"  (p. {label(p['page'], 8)})"
            out.append(f'b{i}p{j} [label="{text}" fillcolor="{soft}" color="{soft}" fontcolor="#1f3a29" fontsize=12];')
            out.append(f'b{i} -> b{i}p{j} [color="{strong}"];')
    return "\n".join(out + ["}"])


def log_query(record: dict) -> None:
    """Kept in the visitor's own session, so every visit starts with an empty dashboard."""
    st.session_state.setdefault("queries", []).append(record)


QUICK_WHOLE_LIMIT = 60_000


def find_evidence(query: str, names: list[str], deep: bool) -> list[dict]:
    hits = retrieve_chunks(question=query, n_results=40)
    hits = [c for c in hits if c["file_name"] in names]
    good = [c for c in hits if not is_junk(c["text"])] or hits
    named = [n for n in names if Path(n).stem.replace("_", " ").lower() in query.replace("_", " ").lower()]
    compare = bool(re.search(r"\b(compare|comparison|versus|vs|both papers|all papers)\b", query, re.I))
    ranked = list(dict.fromkeys(named + [c["file_name"] for c in good]))
    focus = ranked[:3 if compare else (2 if deep else 1)]
    if not focus:
        return []
    whole = whole_paper_chunks(focus)
    if whole and (deep or sum(len(c["text"]) for c in whole) <= QUICK_WHOLE_LIMIT):
        return whole
    chunks = []
    for name in focus:
        raw = retrieve_chunks(question=query, n_results=40, file_name=name)
        chunks += ([c for c in raw if not is_junk(c["text"])] or raw)[:12]
    return chunks


def answer_question(question: str, names: list[str], style: str, deep: bool,
                    history: list[dict], on_text) -> dict:
    started = time.perf_counter()
    chunks, error, answer = [], None, ""
    stderr = io.StringIO()
    try:
        past = [m for m in history if not m.get("error")][-4:]
        previous = [m["content"] for m in past if m["role"] == "user"][-1:]
        chunks = find_evidence(" ".join(previous + [question]), names, deep)
        prompt = build_citation_prompt(question=question, chunks=chunks)
        if past:
            talk = "\n".join(f"{m['role']}: {m['content'][:900]}" for m in past)
            prompt += "\nEarlier conversation, only for understanding what the question refers to:\n" + talk
        prompt += ("\nStart with a direct answer to the question in the first sentence, then explain. "
                   "If the question asks for something the authors do not state under its own heading (for example "
                   "limitations or future work), reason it out from the excerpts instead of refusing, and label it 'My analysis'.")
        prompt += f"\nAnswer style: {STYLES[style]}\nFormat in clean Markdown. Keep every citation as [file_name, p. X]."
        with contextlib.redirect_stderr(stderr):
            answer = ask_model(prompt, on_text=on_text, fast=not deep)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    failures = [x for x in stderr.getvalue().splitlines() if x.startswith("[llm]")]
    seconds = round(time.perf_counter() - started, 1)
    log_query({"time": datetime.now().isoformat(timespec="seconds"), "question": question,
               "seconds": seconds, "failed_attempts": len(failures), "ok": error is None})
    return {"role": "assistant", "content": answer, "error": error, "chunks": chunks,
            "failures": failures, "seconds": seconds}


def render_answer(msg: dict, idx: int) -> None:
    if msg.get("error"):
        st.error(f"Couldn't get an answer. {msg['error']}")
    else:
        st.markdown(msg["content"])
        proof = cited_pages(msg["content"], msg["chunks"])
        if proof:
            with st.expander(":material/verified: See the proof in the paper"):
                for tab, (name, num) in zip(st.tabs([f"Page {n}" for _, n in proof]), proof):
                    img = page_image(name, num)
                    with tab:
                        st.caption(name)
                        if img:
                            st.image(img)
        st.download_button("Save this answer", msg["content"], f"answer_{idx}.md",
                           icon=":material/download:", key=f"save{idx}", on_click="ignore")
    st.caption(f"{msg['seconds']}s")
    if msg.get("error") and msg["failures"]:
        with st.expander("Model retry log"):
            st.code("\n".join(msg["failures"]), language=None)


try:
    papers = get_papers()
except Exception as exc:
    papers = []
    st.error(f"Couldn't read ChromaDB: {exc}")

with st.sidebar:
    st.markdown("### :green[:material/science:] Paper Digest Studio")
    icons = {"Chat": "forum", "Find papers": "travel_explore", "Library": "library_books", "Mind map": "account_tree", "Dashboard": "monitoring"}
    page = st.radio("Navigate", list(icons), key="nav", label_visibility="collapsed",
                    format_func=lambda x: f":material/{icons[x]}: {x}")
    st.divider()
    all_names = [p["file_name"] for p in papers]
    names = all_names
    selected, top_k = [], 8
    st.caption(f"{len(papers)} papers indexed")

HEADERS = {
    "Chat": ("Ask your papers", "Get answers from your library, with the page number to verify each one."),
    "Find papers": ("Discover research", "Pick a field, search a topic and add papers to your library in one click."),
    "Library": ("Your research library", "Every paper you save, already summarised and ready to question."),
    "Mind map": ("Paper mind map", "See a whole paper on one screen: problem, method, results and more."),
    "Dashboard": ("Usage dashboard", "How the assistant is performing."),
}
title, subtitle = HEADERS[page]
st.markdown(f'<div class="head"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

if page == "Chat":
    history = st.session_state.setdefault("history", [])
    if not papers:
        st.info("No papers yet. Add some from **Find papers** or **Library**.")
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    style = c1.segmented_control("Answer style", list(STYLES), default="Simple") or "Simple"
    deep = c2.toggle("Deep answer (slower)", value=False,
                     help="Off: quick answer from the best matching paper. On: reads up to two papers in full with the stronger models.")
    if history and st.button("Clear chat", icon=":material/delete:"):
        history.clear()
        st.rerun()
    for idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg, idx)
    question = st.chat_input("Ask your papers anything...", disabled=not papers)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            live = st.empty()
            live.caption("Finding the right pages...")

            def show(text: str) -> None:
                live.markdown(text + " ▌" if text else "Model is busy, trying another...")

            result = answer_question(question, names, style, deep, history, show)
            live.empty()
        history += [{"role": "user", "content": question}, result]
        st.rerun()

elif page == "Find papers":
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    with st.form("search"):
        field = st.selectbox("Field", list(FIELDS))
        topic = st.text_input("Topic", placeholder="e.g. diabetes, black holes, fraud detection")
        if st.form_submit_button("🔍 Search papers", type="primary"):
            st.session_state.last_search = (field, topic)
    if "last_search" in st.session_state:
        s_field, s_topic = st.session_state.last_search
        results = None
        try:
            with st.spinner("Searching..."):
                results = search_papers(s_field, s_topic)
        except Exception as exc:
            st.error(f"Search didn't work. Check your internet and try again in a minute. ({exc})")
        if results == []:
            st.info("No papers found. Try one or two simpler words.")
        for i, r in enumerate(results or []):
            with st.container(border=True):
                st.markdown(f"**{r['title']}**")
                st.caption(f"{r['authors']} · {r['year']}")
                if r["abstract"]:
                    with st.expander("Abstract"):
                        st.write(r["abstract"])
                left, right = st.columns(2)
                left.link_button("🔗 Open paper", r["page"], width="stretch")
                if right.button("➕ Add to my library", key=f"add{i}", width="stretch"):
                    with st.spinner("Downloading and adding..."):
                        try:
                            ok, message = add_paper(file_name_for(r["title"]), http_get(r["pdf"]))
                        except Exception as exc:
                            ok, message = False, f"Couldn't download it. Use Open paper instead. ({exc})"
                    if ok:
                        st.session_state.flash = message
                        st.rerun()
                    st.warning(message)

elif page == "Library":
    tab_papers, tab_add = st.tabs([":material/description: My papers", ":material/upload_file: Add papers"])
    with tab_add:
        uploads = st.file_uploader("Drop PDFs here", type="pdf", accept_multiple_files=True)
        if uploads and st.button("Add to library", type="primary"):
            results = []
            for up in uploads:
                with st.spinner(f"Adding {up.name}..."):
                    results.append(add_paper(up.name, up.getvalue()))
            st.session_state.added = results
            st.rerun()
        for ok, message in st.session_state.pop("added", []):
            (st.success if ok else st.warning)(message)
    with tab_papers:
        if not papers:
            st.info("No papers yet. Open **Add papers**, or use **Find papers**.")

        @st.fragment(run_every=3 if shared()["busy"] else None)
        def paper_cards() -> None:
            summaries, state = load_summaries(), shared()
            query = st.text_input("Filter", placeholder="Search by title or file name",
                                  label_visibility="collapsed", icon=":material/search:").lower()
            cols = st.columns(2)
            shown = 0
            for p in papers:
                name = p["file_name"]
                info = summaries.get(name)
                title = (info or {}).get("title") or p.get("title") or name
                if query and query not in f"{title} {name}".lower():
                    continue
                with cols[shown % 2].container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(name)
                    if name in state["busy"]:
                        st.caption(":material/hourglass_top: Writing the summary...")
                    elif info and any(info.get("summary_bullets") or []):
                        with st.expander("Read summary"):
                            for label, key in [("Summary", "summary_bullets"), ("Key takeaways", "key_takeaways")]:
                                st.markdown(f"**{label}**\n\n" + "\n".join(f"- {x}" for x in info.get(key) or [] if x))
                    elif (READING_LIST_DIR / name).exists():
                        if name in state["errors"]:
                            st.caption("The summary didn't work last time. Gemini may be busy.")
                        if st.button("Create summary", key=f"sum_{name}", icon=":material/auto_awesome:"):
                            start_summary(name)
                            st.rerun()
                shown += 1
            if papers and not shown:
                st.info("No papers match that search.")

        paper_cards()

elif page == "Mind map":
    if not all_names:
        st.info("Add a paper in **Library** first.")
    else:
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        paper = left.selectbox("Choose a paper", all_names)
        shown = st.session_state.setdefault("shown_maps", set())
        saved = load_maps().get(paper) if paper in shown else None
        if right.button("Make it again" if saved else "Create mind map", type="primary",
                        icon=":material/auto_awesome:", width="stretch"):
            with st.spinner("Reading the paper and drawing the map. This can take up to a minute..."):
                try:
                    if saved or paper not in load_maps():
                        make_map(paper)
                    shown.add(paper)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Couldn't make the map. {type(exc).__name__}: {exc}")
        if saved:
            with st.container(border=True):
                st.graphviz_chart(map_dot(saved), width="stretch")
            st.caption("Page numbers show where each point comes from. Hover over the map for the fullscreen button.")

else:
    records = st.session_state.get("queries", [])
    df = pd.DataFrame(records)
    a, b, c, d = st.columns(4)
    a.metric("Papers indexed", len(papers))
    b.metric("Questions asked", len(df))
    c.metric("Success rate", f"{df['ok'].mean():.0%}" if len(df) else "n/a")
    d.metric("Median response", f"{df['seconds'].median():.1f}s" if len(df) else "n/a")
    if len(df):
        left, right = st.columns(2)
        left.markdown("**Response time (s)**")
        left.line_chart(df["seconds"], color="#3f9b5f")
        right.markdown("**Failed model attempts per question**")
        right.bar_chart(df["failed_attempts"], color="#7fc392")
        st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
    else:
        st.info("Ask a few questions and your stats will show up here.")
