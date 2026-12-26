"""Check every route through the graph with a fake LLM and retriever (no key, no network).

    python -m tests.test_graph
"""
import os
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from src import nodes
from src.graph import answer

DOC = Document(page_content="Deductible is $500.", metadata={"source": "data/a.pdf", "page": 0})


class FakeLLM:
    def __init__(self, relevant=True, grounded=(True,), grader_error=False):
        self.relevant, self.grounded, self.grader_error = relevant, list(grounded), grader_error

    def invoke(self, _messages):
        return SimpleNamespace(content="some text", text=lambda: "some text")

    def with_structured_output(self, schema):
        def grade(_messages):
            if self.grader_error:
                raise RuntimeError("grader down")
            if schema is nodes.DocGrade:
                return schema(relevant=self.relevant)
            return schema(grounded=self.grounded.pop(0))

        return SimpleNamespace(invoke=grade)


def run(**kwargs):
    llm = FakeLLM(**kwargs)
    retriever = SimpleNamespace(invoke=lambda _q: [DOC])
    with (
        patch.object(nodes, "get_chat_model", lambda *a, **k: llm),
        patch.object(nodes, "get_retriever", lambda *a, **k: retriever),
        patch.dict(os.environ, {"TAVILY_API_KEY": ""}),
    ):
        return answer("What is the deductible?")


TRY = ["retrieve", "grade_documents"]
ANSWER = ["generate", "grade_answer"]


def test_happy_path():
    r = run()
    assert r["path"] == TRY + ANSWER
    assert r["grounded"] and r["retries"] == 0
    assert r["sources"] == ["a.pdf p.1"], r["sources"]  # pages are shown 1-based


def test_ungrounded_answer_is_retried():
    r = run(grounded=[False, True])
    assert r["path"] == TRY + ANSWER + ["rewrite_query"] + TRY + ANSWER, r["path"]
    assert r["grounded"] and r["retries"] == 1


def test_still_ungrounded_gets_caveat():
    r = run(grounded=[False, False, False])
    assert r["retries"] == 2 and not r["grounded"]
    assert "may not be fully supported" in r["answer"]


def test_no_relevant_docs_falls_back_without_key():
    r = run(relevant=False)
    assert r["path"] == (TRY + ["rewrite_query"]) * 2 + TRY + ["web_search"] + ANSWER
    assert not r["web_used"] and r["sources"] == []
    assert "could not find" in r["answer"]


def test_grader_errors_fail_safe():
    r = run(grader_error=True)
    assert r["path"] == TRY + ANSWER and r["grounded"]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "-", type(exc).__name__, exc)
    raise SystemExit(failed)
