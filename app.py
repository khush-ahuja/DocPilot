"""Streamlit chat UI.

    streamlit run app.py
"""
import os
import tempfile
from pathlib import Path

import streamlit as st

from docpilot import Settings, create_pilot
from docpilot.embeddings import FastEmbedEmbedder
from docpilot.ingest import chunk_file

EXAMPLES = [
    "How many unused leave days carry over, and when do they lapse?",
    "What is the NX-200's top speed at full load?",
    "Does the company match pension contributions?",  # not in the sample documents: it should say so
]

st.set_page_config(page_title="DocPilot", page_icon="🧭", layout="wide")


@st.cache_resource
def embedder():
    return FastEmbedEmbedder(Settings().embedding_model)


def new_pilot(private: bool):
    """With `private`, documents live in memory and only this browser session can see them."""
    settings = Settings(qdrant_path=":memory:", qdrant_url=None) if private else Settings()
    dp, settings = create_pilot(settings, embedder())
    # Nothing indexed yet: add the bundled sample docs so the demo works immediately
    if dp.store.count() == 0:
        sample_dir = Path(__file__).parent / "sample_docs"
        for f in sorted(sample_dir.glob("*.md")):
            dp.store.add(chunk_file(f, settings.chunk_size, settings.chunk_overlap))
    return dp, settings


@st.cache_resource
def shared_pilot():
    return new_pilot(private=False)


# Visitors to a public deployment must not be able to search each other's uploads, so sharing one
# index between everyone who opens the page has to be asked for.
if os.getenv("SHARED_DOCS", "").lower() in ("1", "true", "yes"):
    dp, settings = shared_pilot()
    shared = True
else:
    if "pilot" not in st.session_state:
        st.session_state.pilot = new_pilot(private=True)
    dp, settings = st.session_state.pilot
    shared = False

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add PDF, Markdown or text", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if uploads and st.button("Index files"):
        with tempfile.TemporaryDirectory() as tmp:
            for u in uploads:
                path = Path(tmp) / u.name
                path.write_bytes(u.getvalue())
                dp.store.delete_source(u.name)
                n = dp.store.add(chunk_file(path, settings.chunk_size, settings.chunk_overlap))
                st.success(f"{u.name}: {n} chunks")
    st.caption(f"{dp.store.count()} chunks indexed")
    for s in dp.store.sources():
        st.write(f"• {s}")
    st.caption("Everyone who opens this page shares these documents." if shared else
               "Uploads are visible only in this browser tab and are gone when it closes.")
    show_trace = st.toggle("Show agent steps", value=True)

st.title("🧭 DocPilot")
st.caption("Ask questions about your documents. Answers cite their sources, and the agent checks itself. "
           "[Code, benchmark and error analysis on GitHub](https://github.com/khush-ahuja/DocPilot)")

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

typed = st.chat_input("Ask about your documents")
clicked = None
if not st.session_state.history and not typed:
    st.write("Try one:")
    for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
        if col.button(example, use_container_width=True):
            clicked = example

if question := typed or clicked:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            r = dp.ask(question)
        st.markdown(r["answer"])
        if not r["grounded"]:
            st.warning("The self-check could not verify every claim against the sources.")
        if r["sources"]:
            with st.expander(f"Sources ({len(r['sources'])})"):
                for s in r["sources"]:
                    page = f", p.{s['page']}" if s["page"] else ""
                    st.markdown(f"**[{s['id']}] {s['source']}{page}** (score {s['score']})")
                    st.caption(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""))
        if show_trace:
            st.caption(" → ".join(r["trace"]) + f"  ·  {r['latency_s']}s")
    st.session_state.history.append({"role": "assistant", "content": r["answer"]})
