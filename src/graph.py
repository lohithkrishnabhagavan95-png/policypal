"""Assemble the self-correcting (Corrective-RAG) LangGraph state machine.

    retrieve -> grade_documents -> [decide] -> generate -> grade_answer -> [decide] -> END
                                      |                                        |
                                      +-> rewrite_query -> retrieve            +-> rewrite_query
                                      +-> web_search -> generate
"""
from functools import lru_cache

from langgraph.graph import StateGraph, START, END

from src.nodes import (
    GraphState,
    MAX_RETRIES,
    retrieve,
    grade_documents,
    rewrite_query,
    web_search,
    generate,
    grade_answer,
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


def answer(question: str) -> dict:
    """Run the graph once and return a clean result dict."""
    graph = build_graph()
    final = graph.invoke(
        {"question": question, "original_question": question, "retries": 0, "path": []}
    )
    docs = final.get("documents", [])
    sources = sorted(
        {
            f"{__import__('os').path.basename(str(d.metadata.get('source','?')))} "
            f"p.{d.metadata.get('page','?')}"
            for d in docs
        }
    )
    return {
        "answer": final.get("generation", ""),
        "sources": sources,
        "path": final.get("path", []),
        "web_used": final.get("web_used", False),
        "retries": final.get("retries", 0),
        "grounded": final.get("grounded", True),
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What does this policy cover?"
    from pprint import pprint

    pprint(answer(q))
