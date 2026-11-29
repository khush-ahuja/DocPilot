---
title: DocPilot MCP
emoji: 🧭
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Agentic RAG (LangGraph + Qdrant) as a hosted MCP server
tags:
  - mcp-server
  - rag
  - langgraph
---

# DocPilot MCP server

Hosted [Model Context Protocol](https://modelcontextprotocol.io) server for
[DocPilot](https://github.com/khush-ahuja/DocPilot), an agentic corrective RAG assistant built with
LangGraph and Qdrant. It answers questions about sample company documents (an employee handbook,
an IT security policy and a product spec) with numbered citations and a grounding check.

**Endpoint (streamable HTTP):** `https://khush-ahuja-docpilot-mcp.hf.space/gradio_api/mcp/`

```json
{
  "mcpServers": {
    "docpilot": { "url": "https://khush-ahuja-docpilot-mcp.hf.space/gradio_api/mcp/" }
  }
}
```

Tools: `ask_documents(question)`, `search_documents(query, k)`, `list_documents()`.
Read-only public demo: questions up to 500 characters, rate limited.

Code, benchmark and error analysis: https://github.com/khush-ahuja/DocPilot
Chat UI: https://docpilot-khush.streamlit.app
