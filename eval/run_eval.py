"""Compare naive RAG vs the self-correcting graph with RAGAS.

    python -m eval.run_eval             # the full set
    python -m eval.run_eval --limit 3   # quick smoke test

eval_set.json matches eval/sample_policy.pdf. If you index your own PDFs, replace the pairs.
The configured LLM_PROVIDER is also the judge.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from src.graph import answer
from src.ingest import get_retriever
from src.llm import ConfigError, get_chat_model, get_embeddings
from src.nodes import format_context
from src.prompts import GENERATE_SYSTEM

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def naive_rag(question: str) -> dict:
    """Plain retrieve-then-generate, no grading/rewrite/fallback: the baseline."""
    docs = get_retriever().invoke(question)
    out = get_chat_model().invoke(
        [
            SystemMessage(GENERATE_SYSTEM),
            HumanMessage(f"Context:\n{format_context(docs)}\n\nQuestion: {question}"),
        ]
    )
    return {"answer": out.text(), "contexts": [d.page_content for d in docs]}


def corrective_rag(question: str) -> dict:
    result = answer(question)
    return {"answer": result["answer"], "contexts": [p["text"] for p in result["passages"]]}


def score(label: str, fn, items: list[dict]) -> dict:
    """Answer every question with fn, then return {metric: (mean, number scored)}."""
    samples = []
    for i, item in enumerate(items, 1):
        print(f"[{label}] answering {i}/{len(items)}", flush=True)
        result = fn(item["question"])
        samples.append(
            {
                "user_input": item["question"],
                "response": result["answer"],
                "retrieved_contexts": result["contexts"] or ["(no relevant context found)"],
                "reference": item["ground_truth"],
            }
        )
    scores = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=METRICS,
        llm=get_chat_model(),
        embeddings=get_embeddings(),
        run_config=RunConfig(timeout=600, max_workers=2),  # gentle on free-tier rate limits
    )
    out = {}
    for m in METRICS:
        valid = [v for v in scores[m.name] if v is not None and not math.isnan(v)]
        out[m.name] = (statistics.mean(valid) if valid else math.nan, len(valid))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only use the first N questions")
    args = parser.parse_args()
    items = json.loads(Path(__file__).with_name("eval_set.json").read_text(encoding="utf-8"))
    items = items[: args.limit]

    naive = score("naive", naive_rag, items)
    corrective = score("self-correcting", corrective_rag, items)

    print("\n=== RESULTS (higher is better; n = questions the judge could score) ===")
    print(f"{'metric':<20}{'naive':>8}{'n':>5}{'self-correcting':>18}{'n':>5}")
    for name in naive:
        (nv, nn), (cv, cn) = naive[name], corrective[name]
        print(f"{name:<20}{nv:>8.3f}{nn:>5}{cv:>18.3f}{cn:>5}")
    print("\nPaste a full run into README.md -> Results.")


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        raise SystemExit(f"Error: {exc}")
