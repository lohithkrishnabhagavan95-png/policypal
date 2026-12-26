"""The HTTP API, with a fake LLM and fake embeddings. Run through `python -m tests`,
which moves data/, the index and the logs to a temporary folder first."""
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import api, ingest
from src.llm import ConfigError
from src.reporting import read_log
from tests.test_graph import ANSWER, TRY, fakes

SAMPLE = Path("eval/sample_policy.pdf").read_bytes()
ingest.get_embeddings = lambda: DeterministicFakeEmbedding(size=32)
client = TestClient(api.app, base_url="http://localhost")


def stream(question="What is the deductible?"):
    r = client.post("/ask/stream", json={"question": question})
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines()]


def test_health_and_page():
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200 and "PolicyPal" in page.text
    for asset in ("style.css", "app.js", "route.js", "text.js", "icon.svg", "fonts/schibsted-grotesk.woff2"):
        assert client.get(f"/{asset}").status_code == 200, asset


def test_ask_returns_the_documented_fields():
    with fakes():
        body = client.post("/ask", json={"question": "What is the deductible?"}).json()
    assert set(body) == {"answer", "sources", "path", "retries", "web_used", "grounded"}


def test_bad_questions_are_rejected():
    for question in ("", "   ", "x" * 2001, None):
        assert client.post("/ask", json={"question": question}).status_code == 422
        assert client.post("/ask/stream", json={"question": question}).status_code == 422


def test_stream_reports_every_step_in_order():
    with fakes(grounded=[False, True]):
        events = stream()
    path = TRY + ANSWER + ["rewrite_query"] + TRY + ANSWER
    assert [e["node"] for e in events if e["type"] == "start"] == path
    assert [e["node"] for e in events if e["type"] == "finish"] == path
    result = events[-1]["result"]
    assert result["path"] == path and result["passages"][0]["page"] == 1
    assert read_log()[-1]["path"] == path  # the same run lands in the reports


def test_failures_are_explained_and_logged_without_leaking_details():
    def boom(*_a, **_k):
        raise RuntimeError("secret internals")

    with fakes(), patch("src.nodes.get_retriever", boom):
        events = stream()
        assert client.post("/ask", json={"question": "hi"}).status_code == 502
    assert events[-1]["type"] == "error" and "secret" not in events[-1]["message"]
    assert read_log()[-1]["error"] == "secret internals"


def test_missing_setup_says_what_to_do():
    def no_key(*_a, **_k):
        raise ConfigError("GROQ_API_KEY is not set.")

    with fakes(), patch("src.nodes.get_chat_model", no_key):
        assert stream()[-1] == {"type": "error", "message": "GROQ_API_KEY is not set."}
        assert client.post("/ask", json={"question": "hi"}).status_code == 503


def test_stopping_early_is_not_logged_as_a_query():
    before = len(read_log())
    with fakes():
        from src.reporting import record_query
        from src.graph import stream_answer

        def run():
            with record_query("stopped"):
                yield from stream_answer("stopped")

        events = run()
        next(events)
        events.close()
    assert len(read_log()) == before


def test_document_lifecycle():
    assert client.get("/api/documents").json() == []
    assert "No documents" in stream()[-1]["message"]  # asking with an empty library

    docs = client.put("/api/documents/My policy.PDF", content=SAMPLE).json()
    assert docs[0]["name"] == "My policy.pdf" and docs[0]["pages"] == 6 and docs[0]["passages"] == 8
    assert client.put("/api/documents/My policy.pdf", content=SAMPLE).status_code == 409
    served = client.get("/api/documents/My policy.pdf")
    assert served.content == SAMPLE and served.headers["content-type"] == "application/pdf"

    assert client.put("/api/documents/second.pdf", content=SAMPLE).status_code == 200
    assert client.post("/api/index").json()[0]["passages"] == 8  # rebuilding never duplicates
    assert [d["name"] for d in client.delete("/api/documents/My policy.pdf").json()] == ["second.pdf"]
    assert client.delete("/api/documents/second.pdf").json() == []
    assert client.delete("/api/documents/second.pdf").status_code == 404
    assert client.post("/api/index").status_code == 422


def test_bad_uploads_are_rejected_and_not_saved():
    assert client.put("/api/documents/notes.txt", content=b"hi").status_code == 422
    assert client.put("/api/documents/broken.pdf", content=b"not a pdf").status_code == 422
    assert client.put("/api/documents/..%5Cevil.pdf", content=SAMPLE).status_code == 422
    assert client.put("/api/documents/..%2Fevil.pdf", content=SAMPLE).status_code in (404, 405)
    with patch.object(api, "MAX_UPLOAD_MB", 0):
        assert client.put("/api/documents/big.pdf", content=SAMPLE).status_code == 413
    assert client.get("/api/documents/..%5Crequirements.txt").status_code == 404
    assert client.get("/api/documents").json() == []


def test_other_hosts_are_refused():
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400


def test_reports():
    report = client.get("/api/reports").json()
    assert report["summary"]["count"] == len(report["queries"]) == len(read_log()) > 0
    assert report["nodes"]["retrieve"] > 0
    assert report["queries"][0]["ts"] >= report["queries"][-1]["ts"]
    assert "LLMOps report" in client.get("/report.html").text
