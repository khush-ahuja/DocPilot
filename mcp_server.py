"""MCP server: use DocPilot from any MCP client (Claude Desktop, Cursor, VS Code, ...).

    python mcp_server.py                       # stdio, for desktop clients
    python mcp_server.py --http --port 8001    # streamable HTTP at /mcp

Tools:
    ask_documents(question)    agentic RAG answer with numbered citations and the agent trace
    search_documents(query,k)  raw vector search, no LLM call
    list_documents()           which files are indexed
    ingest_path(path)          index a file or folder (pdf, md, txt) from the server's filesystem
"""
import argparse
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from docpilot.ingest import SUPPORTED, chunk_file, iter_files

INSTRUCTIONS = (
    "DocPilot answers questions from the user's indexed documents. Prefer ask_documents for questions; "
    "it returns an answer with [n] citations, the cited passages and whether the answer was checked as grounded. "
    "Use search_documents to look at raw passages, list_documents to see what is indexed, "
    "and ingest_path to add files."
)


def build_server(pilot=None, settings=None) -> MCPServer:
    """Builds the MCP server. Pass a pilot (and settings) to inject one, e.g. in tests;
    otherwise the default pilot is created on first use."""
    state = {"pilot": pilot, "settings": settings}

    def get():
        if state["pilot"] is None:
            from docpilot import create_pilot
            state["pilot"], state["settings"] = create_pilot()
        return state["pilot"], state["settings"]

    server = MCPServer("DocPilot", instructions=INSTRUCTIONS, version="1.1.0")

    @server.tool()
    def ask_documents(question: str) -> dict:
        """Answer a question from the indexed documents. Retrieves passages, grades them, rewrites the
        search if nothing relevant is found, answers with [n] citations and checks the answer is grounded."""
        if not question.strip():
            raise ValueError("question is empty")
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

    @server.tool()
    def ingest_path(path: str) -> dict:
        """Index a file or a folder of files (.pdf, .md, .txt) from the server's filesystem.
        Re-ingesting a file replaces its old chunks."""
        pilot, cfg = get()
        p = Path(path).expanduser()
        if not p.exists():
            raise ValueError(f"{path} does not exist")
        files = iter_files([p])
        if not files:
            raise ValueError(f"no supported files ({', '.join(sorted(SUPPORTED))}) found at {path}")
        added = {}
        for f in files:
            pilot.store.delete_source(f.name)
            added[f.name] = pilot.store.add(chunk_file(f, cfg.chunk_size, cfg.chunk_overlap))
        return {"ingested": added, "total_chunks": pilot.store.count()}

    return server


def main():
    ap = argparse.ArgumentParser(description="DocPilot MCP server")
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    server = build_server()
    if a.http:
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
