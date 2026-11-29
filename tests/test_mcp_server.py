"""End-to-end tests of the MCP server through an in-memory MCP client (no network, no API key)."""
import json

import pytest
from conftest import ROOT, ScriptedLLM
from mcp import Client

from docpilot.config import Settings
from docpilot.graph import DocPilot
from mcp_server import build_server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server(store):
    # same chunking as the store fixture, so re-ingesting a file gives the same chunk count
    return build_server(DocPilot(ScriptedLLM(), store), Settings(chunk_size=500, chunk_overlap=80))


def payload(result):
    assert not result.is_error, result.content
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    return json.loads(result.content[0].text)


async def test_lists_the_four_tools(server):
    async with Client(server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
    assert names == {"ask_documents", "search_documents", "list_documents", "ingest_path"}


async def test_ask_returns_cited_grounded_answer(server):
    async with Client(server) as c:
        q = "What payload capacity does the NX-200 robot have?"
        r = payload(await c.call_tool("ask_documents", {"question": q}))
    assert "[1]" in r["answer"] and r["grounded"] is True
    assert r["citations"][0]["source"] == "product_spec_nx200.md"
    assert any("retrieve" in step for step in r["trace"])


async def test_search_and_list(server):
    async with Client(server) as c:
        hits = payload(await c.call_tool("search_documents", {"query": "annual leave days", "k": 3}))
        docs = payload(await c.call_tool("list_documents", {}))
    assert 1 <= len(hits) <= 3 and all({"source", "score", "text"} <= set(h) for h in hits)
    assert "employee_handbook.md" in docs["documents"] and docs["chunks"] > 0


async def test_ingest_path_replaces_old_chunks(server):
    path = str(ROOT / "sample_docs" / "it_security_policy.md")
    async with Client(server) as c:
        before = payload(await c.call_tool("list_documents", {}))["chunks"]
        r = payload(await c.call_tool("ingest_path", {"path": path}))
    assert r["ingested"]["it_security_policy.md"] > 0
    assert r["total_chunks"] == before  # same file re-ingested: old chunks removed first


async def test_bad_inputs_are_tool_errors(server):
    async with Client(server) as c:
        assert (await c.call_tool("ask_documents", {"question": "   "})).is_error
        assert (await c.call_tool("ingest_path", {"path": "/no/such/file.pdf"})).is_error
