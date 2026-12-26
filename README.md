# PolicyPal — a self-correcting RAG agent

A document question-answering agent that **grades its own work**. Instead of plain
retrieve-then-generate, PolicyPal checks whether the retrieved context is actually relevant,
rewrites the question and retries when it isn't, falls back to web search when the knowledge
base comes up empty, and verifies that its final answer is grounded in the sources before
returning it (the *Corrective-RAG / Self-RAG* pattern).

Built with **LangGraph** (orchestration), **LangChain** (retrieval), **Chroma** + local
embeddings (free), and a built-in **LLMOps reporting layer** that logs latency, graph paths,
rewrites, web fallbacks and hallucination flags for every query.

## Architecture

```mermaid
flowchart TD
    A([question]) --> R[retrieve]
    R --> G[grade_documents]
    G -->|relevant docs| GEN[generate]
    G -->|none, retries left| RW[rewrite_query]
    G -->|none, no retries| WEB[web_search fallback]
    RW --> R
    WEB --> GEN
    GEN --> GA[grade_answer]
    GA -->|grounded| E([answer + sources])
    GA -->|ungrounded, retries left| RW
```

Every run is logged to `logs/queries.jsonl`; `scripts/make_report.py` turns that into a
shareable HTML report (also visible in the app's **Reports** tab).

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env          # add your LLM key (Groq/Gemini free tier, or Ollama for local)
# drop PDFs into data/
python -m src.ingest          # build the vector store
streamlit run app.py          # UI with Ask + Reports tabs
# or serve the API:
uvicorn src.api:app --reload  # POST /ask {"question": "..."}
```

## Evaluation

```bash
# fill eval/eval_set.json with real Q/ground-truth pairs from your docs, then:
python -m eval.run_eval
```

This scores **naive RAG vs the self-correcting graph** with RAGAS.

### Results

| Metric | Naive RAG | Self-correcting | 
|---|---|---|
| Faithfulness | _run eval_ | _run eval_ |
| Answer relevancy | _run eval_ | _run eval_ |
| Context precision | _run eval_ | _run eval_ |
| Context recall | _run eval_ | _run eval_ |

_Fill these in from your own `run_eval.py` output — don't guess them._

## Observability

```bash
python -m scripts.make_report   # -> reports/report.html
```

Shows query volume, median/p95 latency, how often a rewrite or web fallback fired, and how
often an answer was flagged ungrounded.

## Project layout

```
src/ingest.py      PDF -> chunks -> Chroma
src/llm.py         provider-swappable chat model + local embeddings
src/prompts.py     prompts + structured grader schemas
src/nodes.py       retrieve / grade / rewrite / web_search / generate / grade_answer
src/graph.py       the LangGraph state machine
src/reporting.py   per-query JSONL logging (LLMOps)
src/api.py         FastAPI endpoint
app.py             Streamlit UI (Ask + Reports)
eval/run_eval.py   RAGAS: naive vs self-correcting
scripts/make_report.py   HTML report from the log
```
