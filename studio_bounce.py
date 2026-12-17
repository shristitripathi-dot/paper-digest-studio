"""Paper Digest Studio: Streamlit UI for paper_digest_rag. Place next to main.py."""
import contextlib
import csv
import html
import io
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from main import _detect_comparison_files
from src.chat import (
    build_citation_prompt,
    list_indexed_papers,
    retrieve_chunks,
    retrieve_for_comparison,
)
from src.config import CSV_LOG_PATH, DATA_DIR, READING_LIST_DIR
from src.indexer import get_collection
from src.llm import generate_text
from src.watcher import process_pdf

FIELDS_FILE = DATA_DIR / "paper_fields.json"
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
ALL_FIELDS = [*FIELDS, "Other"]
QUERY_LOG = DATA_DIR / "ui_queries.jsonl"

st.set_page_config(page_title="Paper Digest Studio", page_icon="📚", layout="wide")
st.markdown("""
<style>
.stApp {background: linear-gradient(160deg, #f4fbf5 0%, #e7f5ea 100%); color: #1f3a29;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #dff0e2; border-right: 1px solid #c5e1cb;}
.hero {padding: 22px 26px; border-radius: 18px; margin-bottom: 14px;
  background: linear-gradient(110deg, #cdebd3 0%, #a9dcb5 100%);
  box-shadow: 0 8px 24px rgba(46, 125, 75, .13);}
.hero h1 {color: #173f27; font-size: 1.75rem; margin: 0; padding: 0;}
.hero p {color: #2f5c3f; margin: 5px 0 0;}
[data-testid="stMetric"], [data-testid="stChatMessage"] {
  background: #ffffff; border: 1px solid #cfe6d4; border-radius: 14px;}
[data-testid="stMetric"] {padding: 12px 16px;}
.stButton button {border-radius: 10px; transition: transform .15s;}
.stButton button:hover {transform: translateY(-1px);}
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


def refresh_chroma() -> None:
    """Drop Chroma's in-process cache so writes from the scan/watch process are visible."""
    try:
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def load_fields() -> dict:
    try:
        return json.loads(FIELDS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def set_field(file_name: str, field: str) -> None:
    data = load_fields()
    data[file_name] = field
    FIELDS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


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


def add_paper(name: str, data: bytes, field: str) -> tuple[bool, str]:
    if not data.lstrip()[:5].startswith(b"%PDF"):
        return False, "That link didn't return a PDF. Open the paper page, download it and upload it in Library."
    dest = READING_LIST_DIR / Path(name).name
    if dest.exists():
        return False, f"{dest.name} is already in your library."
    dest.write_bytes(data)
    try:
        refresh_chroma()
        added = process_pdf(dest, generate_text)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        return False, f"Couldn't process it: {type(exc).__name__}: {exc}"
    if not added:
        return False, "This paper was already processed earlier."
    set_field(dest.name, field)
    return True, f"Added {dest.name}. You can ask about it in Chat."


def log_query(record: dict) -> None:
    with QUERY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def answer_question(question: str, files: list[str], top_k: int, scope: list[str]) -> dict:
    started = time.perf_counter()
    chunks, error, answer = [], None, ""
    stderr = io.StringIO()
    try:
        refresh_chroma()
        targets = files or [f for f in _detect_comparison_files(question) if f in scope]
        if len(targets) >= 2:
            chunks = retrieve_for_comparison(question=question, file_names=targets, k_per_paper=top_k)
        elif targets:
            chunks = retrieve_chunks(question=question, n_results=top_k, file_name=targets[0])
        else:
            res = get_collection().query(
                query_texts=[question], n_results=top_k, where={"file_name": {"$in": scope}},
                include=["documents", "metadatas", "distances"])
            chunks = [{"file_name": m["file_name"], "title": m.get("title", "Untitled"),
                       "page": m.get("page", "?"), "text": t, "distance": x}
                      for t, m, x in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
        prompt = build_citation_prompt(question=question, chunks=chunks)
        with contextlib.redirect_stderr(stderr):
            answer = generate_text(prompt)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    failures = [x for x in stderr.getvalue().splitlines() if x.startswith("[llm]")]
    seconds = round(time.perf_counter() - started, 1)
    log_query({"time": datetime.now().isoformat(timespec="seconds"), "question": question,
               "seconds": seconds, "failed_attempts": len(failures), "ok": error is None})
    return {"role": "assistant", "content": answer, "error": error, "chunks": chunks,
            "failures": failures, "seconds": seconds}


def render_answer(msg: dict) -> None:
    if msg.get("error"):
        st.error(f"Couldn't get an answer. {msg['error']}")
    else:
        st.markdown(msg["content"])
    chunks = msg.get("chunks", [])
    st.caption(f"⏱ {msg['seconds']}s · {len(chunks)} chunks · {len(msg['failures'])} failed model attempts")
    if chunks:
        with st.expander(f"🔎 Sources ({len(chunks)})"):
            for i, c in enumerate(chunks, 1):
                dist = c.get("distance")
                extra = f" · distance {dist:.3f}" if isinstance(dist, (int, float)) else ""
                with st.container(border=True):
                    st.markdown(f"**{i}. {html.escape(str(c['file_name']))} · p. {c['page']}**{extra}")
                    st.text(c["text"])
    if msg["failures"]:
        with st.expander("⚠️ Model retry log"):
            st.code("\n".join(msg["failures"]), language=None)


try:
    refresh_chroma()
    papers = list_indexed_papers()
except Exception as exc:
    papers = []
    st.error(f"Couldn't read ChromaDB: {exc}")

fields = load_fields()
with st.sidebar:
    st.title("📚 Studio")
    page = st.radio("Navigate", ["💬 Chat", "🌍 Find papers", "🗂 Library", "📊 Dashboard"],
                    label_visibility="collapsed")
    st.divider()
    all_names = [p["file_name"] for p in papers]
    present = sorted({fields.get(n, "Other") for n in all_names})
    field_filter = st.selectbox("Research field", ["All fields", *present])
    names = [n for n in all_names if field_filter == "All fields" or fields.get(n, "Other") == field_filter]
    selected = st.multiselect("Search in", names, placeholder="All papers in this field",
                              help="Pick one paper to focus on it, or two or more to compare.")
    top_k = st.slider("Chunks (per paper when comparing)", 1, 15, 5)
    st.divider()
    st.caption(f"{len(papers)} papers indexed")

st.markdown('<div class="hero"><h1>Paper Digest Studio</h1>'
            '<p>Find research from any field and get page-cited answers</p></div>', unsafe_allow_html=True)

if page == "💬 Chat":
    history = st.session_state.setdefault("history", [])
    if not papers:
        st.info("No papers yet. Add some from **Find papers** or **Library**.")
    if history and st.button("🧹 Clear chat"):
        history.clear()
        st.rerun()
    for msg in history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg)
    question = st.chat_input("Ask your papers anything...", disabled=not papers)
    if question:
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Reading your papers..."):
                result = answer_question(question, selected, top_k, names)
            render_answer(result)
        history.append(result)

elif page == "🌍 Find papers":
    st.subheader("Which field do you want to read about?")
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
                    with st.spinner("Downloading, summarising and indexing. This can take a minute..."):
                        try:
                            ok, message = add_paper(file_name_for(r["title"]), http_get(r["pdf"]), s_field)
                        except Exception as exc:
                            ok, message = False, f"Couldn't download it. Use Open paper instead. ({exc})"
                    (st.success if ok else st.warning)(message)

elif page == "🗂 Library":
    st.subheader("Add your own papers")
    up_field = st.selectbox("Field of these papers", ALL_FIELDS)
    uploads = st.file_uploader("Drop PDFs here", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Add to library", type="primary"):
        for up in uploads:
            with st.spinner(f"Processing {up.name}..."):
                ok, message = add_paper(up.name, up.getvalue(), up_field)
            (st.success if ok else st.warning)(message)

    if all_names:
        with st.expander("🏷 Change a paper's field"):
            which = st.selectbox("Paper", all_names)
            current = fields.get(which, "Other")
            new_field = st.selectbox("Field", ALL_FIELDS, index=ALL_FIELDS.index(current), key=f"f_{which}")
            if st.button("Save field"):
                set_field(which, new_field)
                st.rerun()

    st.subheader("Your library")
    rows = []
    if CSV_LOG_PATH.exists():
        with CSV_LOG_PATH.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    if not rows:
        st.info("No digests yet.")
    else:
        query = st.text_input("Filter", placeholder="Title, file name or tag").lower()
        for row in reversed(rows):
            if query and query not in f"{row['title']} {row['file_name']} {row['topic_tags']}".lower():
                continue
            with st.expander(f"📄 {row['title']}"):
                st.caption(f"{row['file_name']} · {row['timestamp_utc']} · {row['topic_tags']}")
                left, right = st.columns(2)
                left.markdown("**Summary**\n\n" + "\n".join(f"- {x}" for x in row["summary_bullets"].split(" | ")))
                right.markdown("**Key takeaways**\n\n" + "\n".join(f"- {x}" for x in row["key_takeaways"].split(" | ")))
        st.download_button("⬇ Download reading log", CSV_LOG_PATH.read_bytes(), "reading_log.csv", "text/csv")

else:
    st.subheader("Dashboard")
    records = []
    if QUERY_LOG.exists():
        for line in QUERY_LOG.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                records.append(json.loads(line))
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