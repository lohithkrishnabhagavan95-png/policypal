"""Compare naive RAG vs the self-correcting graph with RAGAS.

    python -m eval.run_eval

Fill eval/eval_set.json with real question/ground_truth pairs from YOUR documents first.
Prints a table you can paste into the README's Results section.
"""
import json
import os

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_precision,
    context_recall,
)
from langchain_core.messages import HumanMessage, SystemMessage

from src.ingest import get_retriever
from src.llm import get_chat_model
from src.prompts import GENERATE_SYSTEM
from src.graph import answer as graph_answer
from src.nodes import _format_context

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def naive_rag(question: str) -> dict:
    """Plain retrieve-then-generate, no grading/rewrite/fallback — the baseline."""
    docs = get_retriever().invoke(question)
    out = get_chat_model().invoke(
        [
            SystemMessage(GENERATE_SYSTEM),
            HumanMessage(f"Context:\n{_format_context(docs)}\n\nQuestion: {question}"),
        ]
    )
    return {"answer": out.content, "contexts": [d.page_content for d in docs]}


def corrective_rag(question: str) -> dict:
    res = graph_answer(question)
    docs = get_retriever().invoke(question)  # contexts for scoring
    return {"answer": res["answer"], "contexts": [d.page_content for d in docs]}


def build_dataset(fn, items):
    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for it in items:
        r = fn(it["question"])
        rows["question"].append(it["question"])
        rows["answer"].append(r["answer"])
        rows["contexts"].append(r["contexts"])
        rows["ground_truth"].append(it["ground_truth"])
    return Dataset.from_dict(rows)


def main():
    path = os.path.join("eval", "eval_set.json")
    items = json.load(open(path, encoding="utf-8"))

    print("Evaluating NAIVE RAG baseline…")
    naive = evaluate(build_dataset(naive_rag, items), metrics=METRICS)
    print("Evaluating CORRECTIVE (self-correcting) RAG…")
    corrective = evaluate(build_dataset(corrective_rag, items), metrics=METRICS)

    print("\n=== RESULTS (higher is better) ===")
    print(f"{'metric':<20}{'naive':>10}{'corrective':>14}")
    for m in METRICS:
        name = m.name
        nv, cv = naive[name], corrective[name]
        print(f"{name:<20}{nv:>10.3f}{cv:>14.3f}")
    print("\nPaste these into README.md -> Results.")


if __name__ == "__main__":
    main()
