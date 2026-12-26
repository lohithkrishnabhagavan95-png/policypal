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
    GA -->|grounded, or no retries left| E([answer + sources])
    GA -->|ungrounded, retries left| RW
```

Every run is logged to `logs/queries.jsonl`; `scripts/make_report.py` turns that into a
shareable HTML report (also visible in the app's **Reports** tab).

## Quickstart

Needs Python 3.11.

```bash
git clone https://github.com/lohithkrishnabhagavan95-png/policypal.git
cd policypal
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # then add your LLM key
cp eval/sample_policy.pdf data/    # or drop in your own PDFs
python -m src.ingest               # build the vector store
streamlit run app.py               # UI with Ask + Reports tabs
```

`sample_policy.pdf` is a fictional home-insurance policy written for this project. Re-run the
ingest step whenever the PDFs in `data/` change; it rebuilds the index from scratch.

To serve the API instead:

```bash
uvicorn src.api:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is the standard deductible?"}'
```

### Switching LLM provider

Set `LLM_PROVIDER` in `.env`. Embeddings always run locally.

| Provider | `.env` settings |
|---|---|
| Groq (default) | `GROQ_API_KEY`, `GROQ_MODEL` |
| Google Gemini | `GOOGLE_API_KEY`, `GOOGLE_MODEL` |
| Ollama (local, no key) | `OLLAMA_MODEL` |

The model must support tool calling or structured output, because the graders rely on it.
Set `TAVILY_API_KEY` to enable the web fallback. Without it, that step is skipped and PolicyPal
says it could not find an answer.

## Tests

```bash
python -m tests.test_graph    # every route through the graph, no key or network needed
```

## Evaluation

```bash
python -m eval.run_eval --limit 3   # quick check
python -m eval.run_eval             # all 25 questions
```

This scores **naive RAG vs the self-correcting graph** with RAGAS. The 25 question and answer
pairs in `eval/eval_set.json` match the sample policy, so index only that PDF when you run it.
For your own documents, replace the pairs. The configured LLM is also the judge.

### Results

| Metric | Naive RAG | Self-correcting |
|---|---|---|
| Faithfulness |  |  |
| Answer relevancy |  |  |
| Context precision |  |  |
| Context recall |  |  |

_Pending a full `run_eval.py` run._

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
eval/eval_set.json 25 question / ground-truth pairs
eval/sample_policy.pdf   fictional document the pairs refer to
scripts/make_report.py   HTML report from the log
tests/test_graph.py      graph routing tests with a fake LLM
```
