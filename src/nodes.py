"""The individual graph nodes. Each takes the state dict and returns updates."""
import os
from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.ingest import get_retriever
from src.llm import get_chat_model
from src.prompts import (
    DOC_GRADER_SYSTEM,
    REWRITE_SYSTEM,
    GENERATE_SYSTEM,
    ANSWER_GRADER_SYSTEM,
    DocGrade,
    AnswerGrade,
)

MAX_RETRIES = 2


class GraphState(TypedDict, total=False):
    question: str
    original_question: str
    documents: List[Document]
    generation: str
    retries: int
    web_used: bool
    path: List[str]  # node trail, for the demo + reporting


def _retriever():
    return get_retriever(k=int(os.getenv("RETRIEVE_K", "4")))


def retrieve(state: GraphState) -> GraphState:
    docs = _retriever().invoke(state["question"])
    return {"documents": docs, "path": state.get("path", []) + ["retrieve"]}


def grade_documents(state: GraphState) -> GraphState:
    grader = get_chat_model().with_structured_output(DocGrade)
    kept: List[Document] = []
    for d in state["documents"]:
        msg = [
            SystemMessage(DOC_GRADER_SYSTEM),
            HumanMessage(f"Question: {state['question']}\n\nDocument:\n{d.page_content}"),
        ]
        try:
            if grader.invoke(msg).relevant:
                kept.append(d)
        except Exception:
            kept.append(d)  # on grader failure, don't drop the doc
    return {"documents": kept, "path": state.get("path", []) + ["grade_documents"]}


def rewrite_query(state: GraphState) -> GraphState:
    model = get_chat_model(temperature=0.0)
    out = model.invoke(
        [SystemMessage(REWRITE_SYSTEM), HumanMessage(state["question"])]
    )
    return {
        "question": out.content.strip(),
        "retries": state.get("retries", 0) + 1,
        "path": state.get("path", []) + ["rewrite_query"],
    }


def web_search(state: GraphState) -> GraphState:
    """Tavily fallback. If no key, returns no new docs and flags it."""
    path = state.get("path", []) + ["web_search"]
    if not os.getenv("TAVILY_API_KEY"):
        return {"web_used": False, "path": path}
    from langchain_community.tools.tavily_search import TavilySearchResults

    results = TavilySearchResults(max_results=3).invoke({"query": state["question"]})
    web_docs = [
        Document(page_content=r["content"], metadata={"source": r.get("url", "web")})
        for r in results
    ]
    return {
        "documents": state.get("documents", []) + web_docs,
        "web_used": True,
        "path": path,
    }


def _format_context(docs: List[Document]) -> str:
    blocks = []
    for d in docs:
        src = os.path.basename(str(d.metadata.get("source", "unknown")))
        page = d.metadata.get("page", "?")
        blocks.append(f"[source: {src} p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def generate(state: GraphState) -> GraphState:
    docs = state.get("documents", [])
    if not docs:
        return {
            "generation": "I could not find an answer to that in the provided documents.",
            "path": state.get("path", []) + ["generate"],
        }
    context = _format_context(docs)
    out = get_chat_model().invoke(
        [
            SystemMessage(GENERATE_SYSTEM),
            HumanMessage(f"Context:\n{context}\n\nQuestion: {state['question']}"),
        ]
    )
    return {"generation": out.content, "path": state.get("path", []) + ["generate"]}


def grade_answer(state: GraphState) -> GraphState:
    grader = get_chat_model().with_structured_output(AnswerGrade)
    context = _format_context(state.get("documents", []))
    try:
        grounded = grader.invoke(
            [
                SystemMessage(ANSWER_GRADER_SYSTEM),
                HumanMessage(f"Documents:\n{context}\n\nAnswer:\n{state['generation']}"),
            ]
        ).grounded
    except Exception:
        grounded = True
    path = state.get("path", []) + ["grade_answer"]
    if not grounded and state.get("retries", 0) < MAX_RETRIES:
        return {"grounded": False, "path": path}
    if not grounded:
        return {
            "generation": state["generation"]
            + "\n\n(Note: this answer may not be fully supported by the documents.)",
            "grounded": False,
            "path": path,
        }
    return {"grounded": True, "path": path}
