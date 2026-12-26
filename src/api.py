"""FastAPI service. POST /ask {question} -> {answer, sources, path, ...}.

    uvicorn src.api:app --reload
"""
from fastapi import FastAPI
from pydantic import BaseModel

from src.graph import answer
from src.reporting import record_query

app = FastAPI(title="PolicyPal", version="1.0")


class Ask(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):
    with record_query(body.question) as rec:
        result = answer(body.question)
        rec.attach(result)
    return result
