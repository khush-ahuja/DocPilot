"""DocPilot on Hugging Face Spaces: a small web UI plus a hosted MCP server.

Gradio serves the three functions below as MCP tools over streamable HTTP at
/gradio_api/mcp/, and as a web UI at the Space's root. The DocPilot code is pulled from
GitHub at startup, so a restart of the Space picks up the latest main.

Public demo, so it is read-only (no ingest tool), questions are capped at 500 characters
and LLM-backed calls are rate limited. GROQ_API_KEY comes from the Space's secrets.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import gradio as gr

REPO = os.getenv("DOCPILOT_REPO", "https://github.com/khush-ahuja/DocPilot")
SRC = Path(os.getenv("DOCPILOT_SRC", "/tmp/DocPilot"))
if not (SRC / "docpilot").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
sys.path.insert(0, str(SRC))
os.environ.setdefault("QDRANT_PATH", "/tmp/qdrant")

from docpilot import create_pilot  # noqa: E402
from docpilot.ingest import chunk_file  # noqa: E402

MAX_QUESTION_CHARS = 500
ASKS_PER_MINUTE = int(os.getenv("ASKS_PER_MINUTE", "10"))
_lock = threading.Lock()
_state: dict = {}
_calls: list[float] = []


def _pilot():
    """Create the agent once and index the bundled sample docs on a fresh start."""
    with _lock:
        if "pilot" not in _state:
            pilot, settings = create_pilot()
            if pilot.store.count() == 0:
                for f in sorted((SRC / "sample_docs").glob("*.md")):
                    pilot.store.add(chunk_file(f, settings.chunk_size, settings.chunk_overlap))
            _state["pilot"] = pilot
        return _state["pilot"]


def _rate_limit():
    with _lock:
        now = time.monotonic()
        _calls[:] = [t for t in _calls if now - t < 60]
        if len(_calls) >= ASKS_PER_MINUTE:
            wait = int(60 - (now - _calls[0])) + 1
            raise gr.Error(f"Rate limit reached on this public demo, try again in {wait}s.")
        _calls.append(now)


def ask_documents(question: str) -> dict:
    """Answer a question from the indexed company documents (an employee handbook, an IT security
    policy and the NX-200 product spec). The agent retrieves passages, grades them, rewrites the search
    if nothing relevant is found, answers with [n] citations and checks the answer is grounded.

    Args:
        question: The question to answer, up to 500 characters.

    Returns:
        The answer, whether it was checked as grounded, the cited passages, the route taken,
        the number of query rewrites and the agent trace.
    """
    if not question or not question.strip():
        raise gr.Error("Question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise gr.Error(f"Question is longer than {MAX_QUESTION_CHARS} characters.")
    _rate_limit()
    r = _pilot().ask(question)
    return {
        "answer": r["answer"],
        "grounded": r["grounded"],
        "citations": [{"id": s["id"], "source": s["source"], "page": s["page"], "text": s["text"]}
                      for s in r["sources"]],
        "route": r["route"],
        "rewrites": r["rewrites"],
        "trace": r["trace"],
    }


def search_documents(query: str, k: float = 5) -> list[dict]:
    """Vector search over the indexed documents, without an LLM call.

    Args:
        query: What to search for.
        k: How many passages to return (1 to 20).

    Returns:
        The top-k passages with their source file, page and similarity score.
    """
    if not query or not query.strip():
        raise gr.Error("Query is empty.")
    k = max(1, min(int(k), 20))
    return [{"source": h.source, "page": h.page, "score": round(h.score, 4), "text": h.text}
            for h in _pilot().store.search(query, k)]


def list_documents() -> dict:
    """List the indexed files and the total number of chunks.

    Returns:
        The indexed file names and the chunk count.
    """
    pilot = _pilot()
    return {"documents": pilot.store.sources(), "chunks": pilot.store.count()}


try:  # ZeroGPU hardware expects at least one @spaces.GPU function; DocPilot itself runs on CPU
    import spaces

    @spaces.GPU
    def _gpu_probe() -> str:
        return "ok"
except ImportError:
    pass


INTRO = """# 🧭 DocPilot: agentic RAG as an MCP server
Agentic corrective RAG (LangGraph + Qdrant) over sample company documents: an employee handbook,
an IT security policy and a product spec. Every answer comes with numbered citations and a grounding check.

**Use it from Claude Desktop, Cursor, VS Code or any MCP client** with this endpoint (streamable HTTP):

```json
{"mcpServers": {"docpilot": {"url": "https://khush-ahuja-docpilot-mcp.hf.space/gradio_api/mcp/"}}}
```

Code, benchmark and error analysis: [github.com/khush-ahuja/DocPilot](https://github.com/khush-ahuja/DocPilot) ·
Chat UI: [docpilot-khush.streamlit.app](https://docpilot-khush.streamlit.app)
"""

with gr.Blocks(title="DocPilot MCP server") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Ask"):
        q = gr.Textbox(label="Question", placeholder="How many days of annual leave do employees get?")
        ask_out = gr.JSON(label="Answer")
        gr.Button("Ask", variant="primary").click(ask_documents, q, ask_out, api_name="ask_documents")
    with gr.Tab("Search"):
        sq = gr.Textbox(label="Query", placeholder="battery life")
        sk = gr.Slider(1, 20, value=5, step=1, label="k")
        search_out = gr.JSON(label="Passages")
        gr.Button("Search").click(search_documents, [sq, sk], search_out, api_name="search_documents")
    with gr.Tab("Documents"):
        docs_out = gr.JSON(label="Indexed")
        gr.Button("List documents").click(list_documents, None, docs_out, api_name="list_documents")

if __name__ == "__main__":
    demo.launch(mcp_server=True)
