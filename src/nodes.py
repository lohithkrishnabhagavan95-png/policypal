"""The individual graph nodes. Each takes the state dict and returns updates."""
import logging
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
log = logging.getLogger(__name__)


class GraphState(TypedDict, total=False):
    question: str
    original_question: str
    documents: List[Document]
    generation: str
    retries: int
    web_used: bool
    grounded: bool
    checked: bool  # False if the answer grader itself failed
    path: List[str]  # node trail, for the demo + reporting


def retrieve(state: GraphState) -> GraphState:
    docs = get_retriever().invoke(state["question"])
    return {"documents": docs, "path": state.get("path", []) + ["retrieve"]}


def grade_documents(state: GraphState) -> GraphState:
    grader = get_chat_model().with_structured_output(DocGrade)
    prompts = [
        [
            SystemMessage(DOC_GRADER_SYSTEM),
            HumanMessage(f"Question: {state['original_question']}\n\nDocument:\n{d.page_content}"),
        ]
        for d in state["documents"]
    ]
    kept: List[Document] = []
    # Graded in parallel: one slow call per passage is most of the wait otherwise.
    for doc, grade in zip(state["documents"], grader.batch(prompts, return_exceptions=True)):
        if not isinstance(grade, DocGrade):
            log.warning("Document grader failed, keeping the document: %s", grade)
        if not isinstance(grade, DocGrade) or grade.relevant:
            kept.append(doc)
    return {"documents": kept, "path": state.get("path", []) + ["grade_documents"]}


def rewrite_query(state: GraphState) -> GraphState:
    model = get_chat_model()
    out = model.invoke(
        [SystemMessage(REWRITE_SYSTEM), HumanMessage(state["question"])]
    )
    return {
        "question": out.text().strip() or state["question"],
        "retries": state.get("retries", 0) + 1,
        "path": state.get("path", []) + ["rewrite_query"],
    }


def web_search(state: GraphState) -> GraphState:
    """Tavily fallback. If no key, returns no new docs and flags it."""
    path = state.get("path", []) + ["web_search"]
    if not os.getenv("TAVILY_API_KEY"):
        return {"web_used": False, "path": path}
    from langchain_community.tools.tavily_search import TavilySearchResults

    try:
        results = TavilySearchResults(max_results=3).invoke({"query": state["question"]})
        web_docs = [
            Document(page_content=r["content"], metadata={"source": r.get("url", "web")})
            for r in results
        ]
    except Exception as exc:  # noqa: BLE001 (Tavily returns a string on failure, which also lands here)
        log.warning("Web search failed, continuing without it: %s", exc)
        return {"web_used": False, "path": path}
    return {
        "documents": state.get("documents", []) + web_docs,
        "web_used": True,
        "path": path,
    }


def source_label(doc: Document) -> str:
    """'policy.pdf p.3' for a PDF chunk (pypdf pages are 0-based), the full URL for a web result."""
    source = str(doc.metadata.get("source", "unknown"))
    if "page" not in doc.metadata:
        return source
    return f"{os.path.basename(source)} p.{doc.metadata['page'] + 1}"


def format_context(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(f"[source: {source_label(d)}]\n{d.page_content}" for d in docs)


def generate(state: GraphState) -> GraphState:
    docs = state.get("documents", [])
    if not docs:
        return {
            "generation": "I could not find an answer to that in the provided documents.",
            "path": state.get("path", []) + ["generate"],
        }
    context = format_context(docs)
    out = get_chat_model().invoke(
        [
            SystemMessage(GENERATE_SYSTEM),
            HumanMessage(f"Context:\n{context}\n\nQuestion: {state['original_question']}"),
        ]
    )
    return {"generation": out.text(), "path": state.get("path", []) + ["generate"]}


def grade_answer(state: GraphState) -> GraphState:
    path = state.get("path", []) + ["grade_answer"]
    if not state.get("documents"):
        return {"grounded": True, "checked": True, "path": path}  # the fixed "could not find" reply claims nothing
    grader = get_chat_model().with_structured_output(AnswerGrade)
    context = format_context(state["documents"])
    try:
        grounded = grader.invoke(
            [
                SystemMessage(ANSWER_GRADER_SYSTEM),
                HumanMessage(f"Documents:\n{context}\n\nAnswer:\n{state['generation']}"),
            ]
        ).grounded
        checked = True
    except Exception as exc:  # noqa: BLE001
        log.warning("Answer grader failed, treating the answer as grounded: %s", exc)
        grounded, checked = True, False
    if not grounded and state.get("retries", 0) < MAX_RETRIES:
        return {"grounded": False, "checked": checked, "path": path}
    if not grounded:
        return {
            "generation": state["generation"]
            + "\n\n(Note: this answer may not be fully supported by the documents.)",
            "grounded": False,
            "checked": checked,
            "path": path,
        }
    return {"grounded": True, "checked": checked, "path": path}
