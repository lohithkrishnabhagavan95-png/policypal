"""FastAPI service: the JSON API plus the web app in web/.

    uvicorn src.api:app        then open http://localhost:8000
"""
import json
import logging
import os
from collections import Counter
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from scripts.make_report import build as build_report
from src import ingest
from src.graph import answer, stream_answer
from src.llm import PROVIDER, ConfigError, get_embeddings, model_name
from src.reporting import read_log, record_query, summarize

log = logging.getLogger(__name__)
MAX_UPLOAD_MB = 25


@asynccontextmanager
async def lifespan(_app):
    get_embeddings()  # load once up front, so the first question isn't the slow one
    yield


app = FastAPI(title="PolicyPal", version="2.0", lifespan=lifespan)
# There is no login, so only answer to this computer's own names. Stops other sites from reaching
# the API through DNS rebinding. Set ALLOWED_HOSTS if you put it behind a real domain.
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1").split(","),
)


class Ask(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Answer(BaseModel):
    answer: str
    sources: list[str]
    path: list[str]
    retries: int
    web_used: bool
    grounded: bool


def _explain(exc: Exception) -> str:
    """A message the user can act on. Details of anything unexpected stay in the server log."""
    if isinstance(exc, ConfigError):
        return str(exc)
    log.error("Query failed", exc_info=exc)
    if getattr(exc, "status_code", None) == 429 or "429" in str(exc)[:200]:
        return f"{PROVIDER} is rate-limiting requests. Wait a minute, then ask again."
    return f"The language model ({PROVIDER}) did not respond properly. Check it is reachable, then ask again."


# ---- Asking ---------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(body: Ask):
    try:
        with record_query(body.question) as rec:
            result = answer(body.question)
            rec.attach(result)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503 if isinstance(exc, ConfigError) else 502, _explain(exc)) from exc
    return result


@app.post("/ask/stream")
def ask_stream(body: Ask):
    """Same as /ask, but sends one JSON line per event so the page can follow along."""

    def events():
        try:
            with record_query(body.question) as rec:
                for event in stream_answer(body.question):
                    if event["type"] == "result":
                        rec.attach(event["result"])
                    yield json.dumps(event) + "\n"
        except Exception as exc:  # noqa: BLE001
            yield json.dumps({"type": "error", "message": _explain(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ---- Setup, documents, reports --------------------------------------------------
@app.get("/api/status")
def status():
    try:
        model, problem = model_name(), None
    except ConfigError as exc:
        model, problem = None, str(exc)
    return {
        "provider": PROVIDER,
        "model": model,
        "problem": problem,
        "web_search": bool(os.getenv("TAVILY_API_KEY")),
    }


@app.get("/api/documents")
def documents():
    return ingest.list_documents()


@app.get("/api/documents/{name}")
def document_file(name: str):
    path = ingest.pdf_files().get(name)
    if not path:
        raise HTTPException(404, "That document is not in your library.")
    return FileResponse(path, media_type="application/pdf", content_disposition_type="inline", filename=name)


# PUT with a raw body: browsers block other sites from sending this, unlike a multipart form post.
@app.put("/api/documents/{name}")
async def upload_document(name: str, request: Request):
    content = bytearray()
    async for part in request.stream():
        content += part
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"That file is larger than {MAX_UPLOAD_MB} MB.")
    try:
        await run_in_threadpool(ingest.add_document, name, bytes(content))
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return await run_in_threadpool(ingest.list_documents)


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    try:
        ingest.remove_document(name)
    except KeyError as exc:
        raise HTTPException(404, "That document is not in your library.") from exc
    return ingest.list_documents()


@app.post("/api/index")
def rebuild_index():
    try:
        ingest.build_store()
    except ConfigError as exc:
        raise HTTPException(422, str(exc)) from exc
    return ingest.list_documents()


@app.get("/api/reports")
def reports():
    rows = read_log()
    return {
        "summary": summarize(rows),
        "nodes": Counter(node for row in rows for node in row.get("path", [])),
        "queries": rows[:-201:-1],  # newest first, at most 200
    }


@app.get("/report.html")
def report():
    return FileResponse(build_report(), media_type="text/html")


app.mount("/", StaticFiles(directory="web", html=True))
