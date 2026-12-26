# DocPilot: Agentic RAG with LangGraph + Qdrant

![tests](https://github.com/khush-ahuja/DocPilot/actions/workflows/tests.yml/badge.svg) [![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://docpilot-khush.streamlit.app)

**Try it live: [docpilot-khush.streamlit.app](https://docpilot-khush.streamlit.app)** (comes pre-loaded with sample company docs; upload your own PDF too)

**Hosted MCP server: `https://khush-ahuja-docpilot-mcp.hf.space/gradio_api/mcp/`**: connect it to Claude Desktop, Cursor or any MCP client and ask the same docs from your assistant ([details](#use-it-from-an-ai-assistant-or-ide-mcp))

Ask questions about your own PDFs and notes. Unlike plain "retrieve and answer" RAG, DocPilot is an **agent**: it decides whether it needs to search, throws away irrelevant passages, rewrites the search when it finds nothing useful, answers with **citations**, and **checks its own answer** against the sources before replying.

## How the agent works

```mermaid
flowchart LR
    Q([Question]) --> R{Route}
    R -- small talk --> D[Answer directly] --> E([Reply])
    R -- needs documents --> S[Retrieve top-k<br/>from Qdrant]
    S --> G[Grade passages<br/>keep relevant only]
    G -- none relevant --> W[Rewrite query] --> S
    G -- relevant --> A[Answer with<br/>citations]
    A --> C{Grounded<br/>in sources?}
    C -- yes --> E
    C -- no, retry once --> A
```

| Step | Why it matters |
|---|---|
| **Route** | Greetings don't trigger a search. A deterministic rule, not an LLM: see the benchmark below for why |
| **Grade** | The LLM drops retrieved chunks that don't help, so the answer isn't distracted by noise |
| **Rewrite** | Vague questions ("WFH allowance?") get expanded into better queries, up to 2 retries |
| **Cite** | Every claim points to `[n]`, a numbered source with file and page |
| **Self-check** | A second LLM pass flags unsupported claims and forces one stricter rewrite |
| **Abstain** | If nothing relevant is found, it says so instead of guessing |

## Stack

LangGraph (agent graph) · Qdrant (vector DB, local or cloud) · FastEmbed `bge-small-en-v1.5` (local embeddings, no API key) · Groq / OpenAI / Ollama (LLM, configurable) · FastAPI (REST API) · MCP server (tools for AI assistants and IDEs) · Streamlit (chat UI) · Docker + Compose · pytest + GitHub Actions (offline tests, image build and smoke test)

## Results

### Benchmark: SQuAD 2.0, plain RAG vs DocPilot

[`eval/squad_bench.py`](eval/squad_bench.py) builds a corpus from every paragraph of 8 Wikipedia articles in the SQuAD 2.0 dev set (294 paragraphs) and asks 60 questions: 36 answerable and **24 unanswerable ones written to look answerable**. Both systems use the same retriever, top-k, answer model (`qwen/qwen3.8-27b` on Groq) and answer prompt; `openai/gpt-oss-120b` judges every answer against the official SQuAD answers. Run it yourself with [`benchmark_colab.ipynb`](benchmark_colab.ipynb).

**Run 1 (with an LLM router), 25 Nov 2026:**

| | Plain RAG | DocPilot |
|---|---|---|
| Answerable: correct | **94.4%** | 86.1% |
| Unanswerable: correctly says "not found" | 66.7% | 66.7% |
| Overall accuracy | **83.3%** | 78.3% |
| Avg latency | 7.5 s | 11.8 s |
| LLM calls / question | 1.0 | 3.9 |
| Tokens / question | 1,002 | 1,549 |

**DocPilot lost.** Reading the 11 questions where the two systems disagreed showed why:

- **6 of DocPilot's 7 losses came from the router.** It labelled factual questions ("What is the largest university press in the U.S.?") as general knowledge and answered them without searching the documents, and the model then answered from memory.
- **Where it did retrieve, the agent was better at saying "not found":** it correctly declined 3 trick questions that plain RAG answered with made-up facts.
- 1 loss was over-caution: the grader dropped the passage that held the answer.

**Fix:** routing is now a deterministic small-talk rule (greetings, thanks, "what can you do?"); every real question goes through retrieval and grading. This also removes one LLM call per question. Regression tests cover the misrouted questions.

**Run 2 (fixed router), 26 Nov 2026**, same questions, models and settings ([raw results](eval/squad_results_run2_rule_router.json)):

| | Plain RAG | DocPilot |
|---|---|---|
| Answerable: correct | **94.4%** | 91.7% |
| Unanswerable: correctly says "not found" | 66.7% | **70.8%** |
| Overall accuracy | 83.3% | 83.3% |
| Avg latency | 7.8 s | 13.7 s |
| LLM calls / question | 1.0 | 3.3 |
| Tokens / question | 1,002 | 1,794 |

The fix closed the gap: DocPilot went from 78.3% to 83.3% and now ties plain RAG overall. The two systems disagreed on 6 questions, split 3–3:

- DocPilot won by declining 2 trick questions that plain RAG answered with made-up details (e.g. "how much steam did Watt's engine use?", where the source only mentions coal), plus 1 answerable question.
- It lost by being over-cautious twice (the grader dropped the passage holding the answer) and by answering 1 trick question that plain RAG declined.
- Two of the six verdicts are borderline calls by the LLM judge, so at 60 questions treat a difference of 1–2 questions as noise.

Takeaway: with a strong model and clean single-paragraph answers, plain RAG is a hard baseline. DocPilot's grading and grounding steps make it slightly safer on unanswerable questions, but at 3.3x the LLM calls and 1.8x the latency, so it earns its cost only where a wrong answer is expensive. Next: multi-hop questions and noisier documents, where query rewriting should matter more.

**Repeat runs.** Both runs above are single runs, and with 24 unanswerable questions a one-question gap can't be told apart from noise. [`eval/to_evalgate.py`](eval/to_evalgate.py) converts per-run answer logs into the format of [EvalGate](https://github.com/khush-ahuja/EvalGate), which reports confidence intervals, run-to-run flip rates and per-question regressions:

```bash
for i in 0 1 2 3 4; do python eval/squad_bench.py --samples eval/runs/run$i.jsonl --out eval/runs/run$i.json; done
python eval/to_evalgate.py eval/runs/run*.jsonl --out eval/runs/evalgate.jsonl
evalgate compare eval/runs/evalgate.jsonl --baseline plain_rag --candidate docpilot --html eval/runs/report.html
```

Or run all of it in Colab: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khush-ahuja/DocPilot/blob/main/repeat_runs_colab.ipynb) (`repeat_runs_colab.ipynb`, resumable after API rate limits).

**Repeat-run results (5 runs × 60 questions, 600 answers per system).** Overall the two systems tie, but they get different questions right:

| | Plain RAG | DocPilot |
|---|---|---|
| Accuracy (95% CI) | 83.0% (73.0–92.3%) | 84.0% (74.0–93.3%) |
| Answerable (36) | 93.9% | 91.7% |
| Unanswerable (24), correctly declined | 66.7% | 72.5% |
| Flip rate between runs | 1.7% | 1.7% |
| LLM calls / tokens per question | 1.0 / 999 | 3.3 / 1,767 |

Difference +1.0 point (95% CI −7.3 to +9.0), sign test p = 1.0: DocPilot better on 4 questions, worse on 3, tied on 53. EvalGate still fails the comparison, because 3 questions that plain RAG answers correctly in 4–5 of 5 runs DocPilot misses in all 5, which is beyond run-to-run noise. Three of its 4 wins are unanswerable questions where plain RAG answers anyway and DocPilot declines. Full logs and the report: [`eval/runs/`](eval/runs/) ([report.md](eval/runs/report.md)).

## Quick start

```bash
git clone https://github.com/khush-ahuja/DocPilot.git
cd DocPilot
pip install -r requirements.txt
cp .env.example .env        # add your GROQ_API_KEY (from console.groq.com)

python ingest.py sample_docs/          # index the sample documents
streamlit run app.py                   # chat UI at localhost:8501
uvicorn api:app --reload               # or the REST API at localhost:8000/docs
python eval/run_eval.py                # benchmark plain RAG vs the agent
```

The chat UI keeps each visitor's uploads private to their session, as the public demo does. `SHARED_DOCS=1`, set in `.env.example` and `docker-compose.yml`, makes it use the shared index that `ingest.py` and the API write to.

Want it fully local? Set `LLM_PROVIDER=ollama` and `LLM_MODEL=llama3.1` and run Ollama, so no data leaves your machine.

### API

```bash
curl -F "files=@handbook.pdf" localhost:8000/ingest
curl -H "Content-Type: application/json" \
     -d '{"question": "How many leave days can I carry over?"}' localhost:8000/ask
```

The response contains `answer`, `sources` (file, page, score, text), `grounded`, `rewrites` and an agent `trace`. `grounded` is true only when the self-check said so: an unreadable reply from the checker is retried once, then reported as not grounded.

### Use it from an AI assistant or IDE (MCP)

`mcp_server.py` exposes DocPilot as a [Model Context Protocol](https://modelcontextprotocol.io) server, so any MCP client (Claude Desktop, Cursor, VS Code, your own agent) can query your documents:

| Tool | What it does |
|---|---|
| `ask_documents(question)` | Full agent run: answer with `[n]` citations, the cited passages, the grounding verdict and the trace |
| `search_documents(query, k)` | Raw vector search, no LLM call |
| `list_documents()` | Indexed files and chunk count |
| `ingest_path(path)` | Index a file or folder (.pdf, .md, .txt) inside the allowed ingest folders; re-ingesting replaces old chunks |

**Guards.** An MCP tool that reads files runs on an agent's say-so, so `ingest_path` only reads inside the folders given by `--ingest-root` (repeatable) or `DOCPILOT_INGEST_ROOTS` (default: the working directory). Paths that resolve outside them, including through symlinks, are refused, and a call is capped at 200 files of up to 25 MB each. The read tools carry `readOnlyHint`, so clients can auto-approve them and still ask before an ingest. Tests cover each refusal.

**Hosted (nothing to install).** A public, read-only instance runs on [Hugging Face Spaces](https://huggingface.co/spaces/khush-ahuja/docpilot-mcp) with the sample docs indexed:

```json
{
  "mcpServers": {
    "docpilot": { "url": "https://khush-ahuja-docpilot-mcp.hf.space/gradio_api/mcp/" }
  }
}
```

It exposes `ask_documents`, `search_documents` and `list_documents` (no `ingest_path`, so no filesystem access), caps questions at 500 characters and rate-limits LLM calls. The Space also has a small web UI for trying the tools; its code is in [`deploy/hf-space`](deploy/hf-space). To self-host the same read-only setup anywhere, run `python mcp_server.py --http --public` (or the Docker image with that command).

**Local, on your own documents.** Add it to your client's MCP config (stdio):

```json
{
  "mcpServers": {
    "docpilot": {
      "command": "python",
      "args": ["/path/to/DocPilot/mcp_server.py", "--ingest-root", "/path/to/your/docs"],
      "env": {"GROQ_API_KEY": "your-key", "QDRANT_PATH": "/path/to/DocPilot/qdrant_data"}
    }
  }
}
```

Or serve it over HTTP: `python mcp_server.py --http --port 8001` (endpoint `/mcp`).

### Run with Docker

```bash
cp .env.example .env            # add your GROQ_API_KEY
docker compose up --build       # API :8000, MCP over HTTP :8001/mcp, UI :8501, Qdrant :6333
```

The image bakes in the embedding model, runs as a non-root user and has a health check. All three services share one Qdrant server, so a file ingested through the API is immediately searchable from the MCP server and the UI. CI builds the image on every push and smoke-tests both the API and the MCP server inside it.

### Tracing

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to trace every graph step (route, retrieve, grade, rewrite, generate, check) in LangSmith; LangGraph picks these up automatically.

## Project structure

```
docpilot/
  graph.py       LangGraph agent: route, retrieve, grade, rewrite, generate, self-check
  store.py       Qdrant wrapper (idempotent upserts, delete by source, search)
  ingest.py      PDF/Markdown/text loading and paragraph-aware chunking
  embeddings.py  FastEmbed backend (plus a hashing embedder for tests)
  prompts.py     all prompts in one place
  llm.py         Groq / OpenAI / Ollama factory, robust JSON parsing
api.py           FastAPI service
mcp_server.py    MCP server (stdio or streamable HTTP)
app.py           Streamlit chat UI with sources and agent trace
ingest.py        command-line indexing
eval/            QA set and plain-RAG vs agent benchmark
tests/           offline tests using a scripted fake LLM (no API key needed)
Dockerfile, docker-compose.yml
```

## Tests

```bash
pytest -q
```

The tests run without any API key or model download. They cover chunking, idempotent indexing, citations, routing, the rewrite loop, clean abstention, the grounding retry, an unreadable grounding check not counting as a pass, the API and the MCP server (driven end to end through an in-memory MCP client).

## Ideas for next steps

- Hybrid search (BM25 + dense) and a cross-encoder reranker
- Conversation memory for follow-up questions
- Streaming responses
