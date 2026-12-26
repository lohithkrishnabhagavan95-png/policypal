"""Assemble the self-correcting (Corrective-RAG) LangGraph state machine.

    retrieve -> grade_documents -> [decide] -> generate -> grade_answer -> [decide] -> END
                                      |                                        |
                                      +-> rewrite_query -> retrieve            +-> rewrite_query
                                      +-> web_search -> generate
"""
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


def answer(question: str, on_step=None) -> dict:
    """Run the graph once and return a clean result dict.

    on_step, if given, is called with the node path so far after each node finishes.
    """
    final = {"question": question, "original_question": question, "retries": 0, "path": []}
    for final in build_graph().stream(final, stream_mode="values"):
        if on_step and final["path"]:
            on_step(final["path"])
    docs = final.get("documents", [])
    return {
        "answer": final.get("generation", ""),
        "sources": sorted({source_label(d) for d in docs}),
        "contexts": [d.page_content for d in docs],
        "path": final["path"],
        "web_used": final.get("web_used", False),
        "retries": final["retries"],
        "grounded": final.get("grounded", True),
    }


if __name__ == "__main__":
    import sys
    from pprint import pprint

    try:
        result = answer(" ".join(sys.argv[1:]) or "What does this policy cover?")
        pprint({k: v for k, v in result.items() if k != "contexts"})
    except ConfigError as exc:
        sys.exit(f"Error: {exc}")
