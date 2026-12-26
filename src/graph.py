"""Assemble the self-correcting (Corrective-RAG) LangGraph state machine.

    retrieve -> grade_documents -> [decide] -> generate -> grade_answer -> [decide] -> END
                                      |                                        |
                                      +-> rewrite_query -> retrieve            +-> rewrite_query
                                      +-> web_search -> generate
"""
import os
from functools import lru_cache

from langgraph.graph import StateGraph, START, END

from src.llm import ConfigError
from src.nodes import (
    GraphState,
    MAX_RETRIES,
    retrieve,
    grade_documents,
    rewrite_query,
    web_search,
    generate,
    grade_answer,
    source_label,
)


def decide_after_grading(state: GraphState) -> str:
    """Relevant docs -> generate. Otherwise retry, then fall back to web."""
    if state.get("documents"):
        return "generate"
    if state.get("retries", 0) < MAX_RETRIES:
        return "rewrite_query"
    return "web_search"


def decide_after_answer(state: GraphState) -> str:
    """Ungrounded answer with retries left -> rewrite and try again."""
    if not state.get("grounded", True) and state.get("retries", 0) < MAX_RETRIES:
        return "rewrite_query"
    return END


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("web_search", web_search)
    g.add_node("generate", generate)
    g.add_node("grade_answer", grade_answer)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query", "web_search": "web_search"},
    )
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "grade_answer")
    g.add_conditional_edges(
        "grade_answer", decide_after_answer, {"rewrite_query": "rewrite_query", END: END}
    )
    return g.compile()


def _detail(node: str, update: dict) -> dict:
    """The one fact worth showing about a finished step."""
    if node in ("retrieve", "grade_documents", "web_search"):
        return {"passages": len(update.get("documents", []))}
    if node == "rewrite_query":
        return {"question": update["question"]}
    if node == "grade_answer":
        return {"grounded": update["grounded"]}
    return {}


def stream_answer(question: str):
    """Run the graph, yielding {"type": "start" | "finish", "node": ...} events as it goes.

    The last event is {"type": "result", "result": {...}}.
    """
    state = {"question": question, "original_question": question, "retries": 0, "path": []}
    for mode, data in build_graph().stream(state, stream_mode=["tasks", "values"]):
        if mode == "values":
            state = data
        elif "result" in data:
            yield {"type": "finish", "node": data["name"], **_detail(data["name"], dict(data["result"]))}
        else:
            yield {"type": "start", "node": data["name"]}

    docs = state.get("documents", [])
    yield {
        "type": "result",
        "result": {
            "answer": state.get("generation", ""),
            "sources": sorted({source_label(d) for d in docs}),
            "passages": [
                {
                    "label": source_label(d),
                    "source": os.path.basename(str(d.metadata.get("source", ""))),
                    "page": d.metadata["page"] + 1 if "page" in d.metadata else None,
                    "text": d.page_content,
                }
                for d in docs
            ],
            "path": state["path"],
            "web_used": state.get("web_used", False),
            "retries": state["retries"],
            "grounded": state.get("grounded", True),
            "checked": state.get("checked", True),
        },
    }


def answer(question: str) -> dict:
    """Run the graph once and return the result dict."""
    for event in stream_answer(question):
        pass
    return event["result"]


if __name__ == "__main__":
    import sys
    from pprint import pprint

    try:
        result = answer(" ".join(sys.argv[1:]) or "What does this policy cover?")
        pprint({k: v for k, v in result.items() if k != "passages"})
    except ConfigError as exc:
        sys.exit(f"Error: {exc}")
