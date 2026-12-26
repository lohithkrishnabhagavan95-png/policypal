"""All prompt templates and the Pydantic schemas the graders return."""
from pydantic import BaseModel, Field


# ---- Structured grader outputs -------------------------------------------------
class DocGrade(BaseModel):
    """Is a single retrieved chunk relevant to the question?"""

    relevant: bool = Field(description="True if the document helps answer the question.")


class AnswerGrade(BaseModel):
    """Is the generated answer grounded in the retrieved documents?"""

    grounded: bool = Field(
        description="True if every claim in the answer is supported by the documents."
    )


# ---- Prompt strings ------------------------------------------------------------
DOC_GRADER_SYSTEM = (
    "You are a grader deciding if a retrieved document is relevant to a user question. "
    "It is relevant if it contains information that would help answer the question, even "
    "partially. Be lenient: answer true unless the document is clearly off-topic."
)

REWRITE_SYSTEM = (
    "You rewrite a user question to improve document retrieval. Produce a single, clearer, "
    "keyword-rich version of the question. Return only the rewritten question, nothing else."
)

GENERATE_SYSTEM = (
    "You are PolicyPal, a careful assistant. Answer the question using ONLY the provided "
    "context. Cite the source for each fact as [source: <file> p.<page>]. If the context does "
    "not contain the answer, say you could not find it in the documents — do not invent facts."
)

ANSWER_GRADER_SYSTEM = (
    "You check whether an answer is fully grounded in the provided documents. Answer true only "
    "if every factual claim is supported by the documents. Hallucinated or unsupported claims "
    "mean false."
)
