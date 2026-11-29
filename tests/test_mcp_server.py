"""End-to-end tests of the MCP server through an in-memory MCP client (no network, no API key)."""
import json

import pytest
from conftest import ROOT, ScriptedLLM
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from docpilot.config import Settings
from docpilot.graph import DocPilot
from mcp_server import RateLimiter, build_server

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


@pytest.fixture
def public_server(store):
    return build_server(DocPilot(ScriptedLLM(), store), Settings(chunk_size=500, chunk_overlap=80),
                        public=True, asks_per_minute=2)


async def test_public_mode_has_no_filesystem_access(public_server):
    async with Client(public_server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
    assert names == {"ask_documents", "search_documents", "list_documents"}


async def test_public_mode_caps_question_length_and_rate(public_server):
    async with Client(public_server) as c:
        long_q = await c.call_tool("ask_documents", {"question": "x" * 501})
        assert long_q.is_error
        for _ in range(2):
            payload(await c.call_tool("ask_documents", {"question": "What is the battery life of the NX-200?"}))
        limited = await c.call_tool("ask_documents", {"question": "What is the battery life of the NX-200?"})
    assert limited.is_error
    assert "rate limit" in limited.content[0].text


def test_rate_limiter_window_slides():
    now = [0.0]
    rl = RateLimiter(2, per_seconds=60, clock=lambda: now[0])
    rl.check()
    rl.check()
    with pytest.raises(ToolError):
        rl.check()
    now[0] = 61.0
    rl.check()
