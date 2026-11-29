"""MCP server: use DocPilot from any MCP client (Claude Desktop, Cursor, VS Code, ...).

    python mcp_server.py                       # stdio, for desktop clients
    python mcp_server.py --http --port 8001    # streamable HTTP at /mcp
    python mcp_server.py --http --public       # hosted demo: read-only, sample docs, rate limited

Tools:
    ask_documents(question)    agentic RAG answer with numbered citations and the agent trace
    search_documents(query,k)  raw vector search, no LLM call
    list_documents()           which files are indexed
    ingest_path(path)          index a file or folder (pdf, md, txt) from the server's filesystem
"""
import argparse
import os
import threading
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from docpilot.ingest import SUPPORTED, chunk_file, iter_files

INSTRUCTIONS = (
    "DocPilot answers questions from the user's indexed documents. Prefer ask_documents for questions; "
    "it returns an answer with [n] citations, the cited passages and whether the answer was checked as grounded. "
    "Use search_documents to look at raw passages, list_documents to see what is indexed, "
    "and ingest_path to add files."
)


SAMPLE_DIR = Path(__file__).parent / "sample_docs"
MAX_QUESTION_CHARS = 500


class RateLimiter:
    """Sliding-window limit on LLM-backed calls, so a public endpoint can't drain the API quota."""

    def __init__(self, max_calls: int, per_seconds: float = 60.0, clock=time.monotonic):
        self.max_calls, self.per, self.clock = max_calls, per_seconds, clock
        self.calls: list[float] = []
        self.lock = threading.Lock()

    def check(self):
        with self.lock:
            now = self.clock()
            self.calls = [t for t in self.calls if now - t < self.per]
            if len(self.calls) >= self.max_calls:
                wait = int(self.per - (now - self.calls[0])) + 1
                raise ToolError(f"rate limit reached on this public demo, try again in {wait}s")
            self.calls.append(now)


def index_samples(pilot, settings):
    """Index the bundled sample docs when the store is empty (fresh hosted deployment)."""
    if pilot.store.count() == 0:
        for f in sorted(SAMPLE_DIR.glob("*.md")):
            pilot.store.add(chunk_file(f, settings.chunk_size, settings.chunk_overlap))


def build_server(pilot=None, settings=None, public: bool = False, asks_per_minute: int = 10) -> MCPServer:
    """Builds the MCP server. Pass a pilot (and settings) to inject one, e.g. in tests;
    otherwise the default pilot is created on first use.

    public=True is for a hosted demo: ingest_path is not exposed (no filesystem access),
    the sample docs are indexed, questions are length-capped and LLM calls are rate limited."""
    state = {"pilot": pilot, "settings": settings}
    limiter = RateLimiter(asks_per_minute) if public else None

    def get():
        if state["pilot"] is None:
            from docpilot import create_pilot
            state["pilot"], state["settings"] = create_pilot()
            if public:
                index_samples(state["pilot"], state["settings"])
        return state["pilot"], state["settings"]

    instructions = INSTRUCTIONS
    if public:
        instructions = INSTRUCTIONS.replace(", and ingest_path to add files", "") + (
            " This hosted demo indexes sample company documents (an employee handbook, an IT security "
            "policy and a product spec); it is read-only.")
    server = MCPServer("DocPilot", instructions=instructions, version="1.2.0",
                       website_url="https://github.com/khush-ahuja/DocPilot")

    @server.tool()
    def ask_documents(question: str) -> dict:
        """Answer a question from the indexed documents. Retrieves passages, grades them, rewrites the
        search if nothing relevant is found, answers with [n] citations and checks the answer is grounded."""
        if not question.strip():
            raise ToolError("question is empty")
        if public and len(question) > MAX_QUESTION_CHARS:
            raise ToolError(f"question is longer than {MAX_QUESTION_CHARS} characters")
        if limiter:
            limiter.check()
        pilot, _ = get()
        r = pilot.ask(question)
        return {
            "answer": r["answer"],
            "grounded": r["grounded"],
            "citations": [{"id": s["id"], "source": s["source"], "page": s["page"], "text": s["text"]}
                          for s in r["sources"]],
            "route": r["route"],
            "rewrites": r["rewrites"],
            "trace": r["trace"],
        }

    @server.tool()
    def search_documents(query: str, k: int = 5) -> list[dict]:
        """Vector search over the indexed documents (no LLM call). Returns the top-k passages with scores."""
        pilot, _ = get()
        k = max(1, min(k, 20))
        return [{"source": h.source, "page": h.page, "score": round(h.score, 4), "text": h.text}
                for h in pilot.store.search(query, k)]

    @server.tool()
    def list_documents() -> dict:
        """List the indexed files and the total number of chunks."""
        pilot, _ = get()
        return {"documents": pilot.store.sources(), "chunks": pilot.store.count()}

    if public:
        _add_public_routes(server)
        return server

    @server.tool()
    def ingest_path(path: str) -> dict:
        """Index a file or a folder of files (.pdf, .md, .txt) from the server's filesystem.
        Re-ingesting a file replaces its old chunks."""
        pilot, cfg = get()
        p = Path(path).expanduser()
        if not p.exists():
            raise ToolError(f"{path} does not exist")
        files = iter_files([p])
        if not files:
            raise ToolError(f"no supported files ({', '.join(sorted(SUPPORTED))}) found at {path}")
        added = {}
        for f in files:
            pilot.store.delete_source(f.name)
            added[f.name] = pilot.store.add(chunk_file(f, cfg.chunk_size, cfg.chunk_overlap))
        return {"ingested": added, "total_chunks": pilot.store.count()}

    return server


LANDING = """<!doctype html><html><head><meta charset="utf-8"><title>DocPilot MCP server</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px;line-height:1.5;color:#222}
code,pre{background:#f3f3f3;border-radius:4px}pre{padding:12px;overflow:auto}code{padding:1px 4px}</style></head><body>
<h1>DocPilot MCP server</h1>
<p>A hosted <a href="https://modelcontextprotocol.io">Model Context Protocol</a> server for
<a href="https://github.com/khush-ahuja/DocPilot">DocPilot</a>, an agentic corrective RAG assistant
(LangGraph + Qdrant). Connect any MCP client and ask questions about the sample company documents:
an employee handbook, an IT security policy and a product spec.</p>
<h2>Connect</h2>
<p>Endpoint (streamable HTTP): <code>{url}</code></p>
<pre>{
  "mcpServers": {
    "docpilot": { "url": "{url}" }
  }
}</pre>
<p>Or try it in the browser with the MCP Inspector: <code>npx @modelcontextprotocol/inspector</code>,
choose "Streamable HTTP" and paste the endpoint.</p>
<h2>Tools</h2>
<ul><li><code>ask_documents(question)</code>: answer with [n] citations, grounding check and agent trace</li>
<li><code>search_documents(query, k)</code>: top-k passages, no LLM call</li>
<li><code>list_documents()</code>: indexed files and chunk count</li></ul>
<p>Public demo: read-only, questions up to 500 characters, rate limited.
Live chat UI: <a href="https://docpilot-khush.streamlit.app">docpilot-khush.streamlit.app</a></p>
</body></html>"""


def _add_public_routes(server: MCPServer):
    from starlette.responses import HTMLResponse, JSONResponse

    @server.custom_route("/", methods=["GET"])
    async def landing(request):
        base = os.environ.get("PUBLIC_URL") or str(request.base_url).rstrip("/")
        if base.startswith("http://") and request.headers.get("x-forwarded-proto") == "https":
            base = "https://" + base[len("http://"):]
        return HTMLResponse(LANDING.replace("{url}", base.rstrip("/") + "/mcp"))

    @server.custom_route("/health", methods=["GET"])
    async def health(request):
        return JSONResponse({"status": "ok"})


def main():
    ap = argparse.ArgumentParser(description="DocPilot MCP server")
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default=None, help="default 127.0.0.1, or 0.0.0.0 with --public")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8001)))
    ap.add_argument("--public", action="store_true",
                    help="hosted demo mode: read-only, sample docs, length cap and rate limit")
    ap.add_argument("--asks-per-minute", type=int, default=int(os.environ.get("ASKS_PER_MINUTE", 10)))
    a = ap.parse_args()
    server = build_server(public=a.public, asks_per_minute=a.asks_per_minute)
    if a.http:
        host = a.host or ("0.0.0.0" if a.public else "127.0.0.1")
        # stateless: every request stands alone, which suits a hosted server behind a proxy that may restart
        server.run("streamable-http", host=host, port=a.port, stateless_http=a.public)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
