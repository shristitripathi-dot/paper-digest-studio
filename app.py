"""Paper Digest Studio: Streamlit UI for paper_digest_rag. Place next to main.py."""
import contextlib
import csv
import html
import io
import json
import os
import re
import subprocess
import sys
import time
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
from src.config import BASE_DIR, CSV_LOG_PATH, DATA_DIR, READING_LIST_DIR
from src.llm import generate_text

WATCH_LOG = DATA_DIR / "ui_automation.log"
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


def refresh_chroma() -> None:
    """Drop Chroma's in-process cache so writes from the scan/watch process are visible."""
    try:
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


@st.cache_resource
def job_state() -> dict:
    return {"proc": None, "name": None}


def running_job() -> str | None:
    job = job_state()
    if job["proc"] is not None and job["proc"].poll() is None:
        return job["name"]
    return None


def start_job(name: str, args: list[str]) -> None:
    if running_job():
        return
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with WATCH_LOG.open("a", encoding="utf-8") as log:
        log.write(f"\n--- {name} started {datetime.now():%Y-%m-%d %H:%M:%S} ---\n")
        log.flush()
        proc = subprocess.Popen(
            [sys.executable, "-u", *args], cwd=BASE_DIR, env=env,
            stdout=log, stderr=subprocess.STDOUT,
        )
    job_state().update(proc=proc, name=name)


def stop_job() -> None:
    proc = job_state()["proc"]
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def log_query(record: dict) -> None:
    with QUERY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def answer_question(question: str, files: list[str], top_k: int) -> dict:
    started = time.perf_counter()
    chunks, error, answer = [], None, ""
    stderr = io.StringIO()
    try:
        refresh_chroma()
        targets = files or _detect_comparison_files(question)
        if len(targets) >= 2:
            chunks = retrieve_for_comparison(question=question, file_names=targets, k_per_paper=top_k)
        elif targets:
            chunks = retrieve_chunks(question=question, n_results=top_k, file_name=targets[0])
        else:
            chunks = retrieve_chunks(question=question, n_results=top_k)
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

with st.sidebar:
    st.title("📚 Studio")
    page = st.radio("Navigate", ["💬 Chat", "🗂 Library", "⚡ Automation", "📊 Dashboard"],
                    label_visibility="collapsed")
    st.divider()
    names = [p["file_name"] for p in papers]
    selected = st.multiselect("Search in", names, placeholder="All papers",
                              help="Pick one paper to focus on it, or two or more to compare.")
    top_k = st.slider("Chunks (per paper when comparing)", 1, 15, 5)
    st.divider()
    job = running_job()
    st.markdown(f"🟢 **{job} running**" if job else "⚪ Automation idle")
    st.caption(f"{len(papers)} papers indexed")

st.markdown('<div class="hero"><h1>Paper Digest Studio</h1>'
            '<p>Automated paper ingestion with page-cited answers</p></div>', unsafe_allow_html=True)

if page == "💬 Chat":
    history = st.session_state.setdefault("history", [])
    if not papers:
        st.info("No papers indexed yet. Add PDFs in **Library**, then run a scan in **Automation**.")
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
                result = answer_question(question, selected, top_k)
            render_answer(result)
        history.append(result)

elif page == "🗂 Library":
    st.subheader("Add papers")
    uploads = st.file_uploader("Drop PDFs here", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Save to Reading_List", type="primary"):
        for up in uploads:
            dest = READING_LIST_DIR / Path(up.name).name
            if dest.exists():
                st.warning(f"{dest.name} already exists, so it was not overwritten.")
            else:
                dest.write_bytes(up.getvalue())
                st.success(f"Saved {dest.name}")
        st.caption("Run a scan in Automation to index them (a running watcher does it automatically).")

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

elif page == "⚡ Automation":
    st.subheader("RPA control center")
    busy = running_job() is not None
    a, b, c, d = st.columns(4)
    if a.button("▶ Scan now", disabled=busy, width="stretch"):
        start_job("Scan", ["main.py", "scan"])
        st.rerun()
    if b.button("👁 Start watcher", disabled=busy, width="stretch"):
        start_job("Watcher", ["main.py", "watch"])
        st.rerun()
    if c.button("🧪 Run evals", disabled=busy, width="stretch"):
        start_job("Evals", ["eval_qa.py"])
        st.rerun()
    if d.button("⏹ Stop", disabled=not busy, width="stretch"):
        stop_job()
        st.rerun()

    @st.fragment(run_every=2)
    def live_log() -> None:
        now = running_job()
        st.markdown(f"🟢 **{now} is running**" if now else "⚪ **Idle**")
        if now != job:
            st.rerun(scope="app")
        text = WATCH_LOG.read_text(encoding="utf-8", errors="replace") if WATCH_LOG.exists() else ""
        st.code("\n".join(text.splitlines()[-200:]) or "Logs will appear here.", language=None)

    live_log()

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
        left.line_chart(df["seconds"])
        right.markdown("**Failed model attempts per question**")
        right.bar_chart(df["failed_attempts"])
        st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
    else:
        st.info("Ask a few questions and your stats will show up here.")
