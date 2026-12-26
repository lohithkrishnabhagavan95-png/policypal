"""FastAPI service. POST /ask {question} -> {answer, sources, path, retries, web_used, grounded}.

    uvicorn src.api:app --reload
"""
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from src.graph import answer
from src.llm import ConfigError
from src.reporting import record_query

app = FastAPI(title="PolicyPal", version="1.0")


class Ask(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Answer(BaseModel):
    answer: str
    sources: list[str]
    path: list[str]
    retries: int
    web_used: bool
    grounded: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(body: Ask):
    try:
        with record_query(body.question) as rec:
            result = answer(body.question)
            rec.attach(result)
    except ConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return result
