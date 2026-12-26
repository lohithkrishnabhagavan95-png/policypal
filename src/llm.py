"""Provider-swappable chat model + local embeddings.

Set LLM_PROVIDER in .env to one of: groq (default), google, ollama.
Embeddings always run locally (sentence-transformers) so they are free.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()


@lru_cache(maxsize=1)
def get_chat_model(temperature: float = 0.0):
    """Return a LangChain chat model for the configured provider."""
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )
    if PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GOOGLE_MODEL", "gemini-1.5-flash"),
            temperature=temperature,
            api_key=os.getenv("GOOGLE_API_KEY"),
        )
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=temperature,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {PROVIDER!r}")


@lru_cache(maxsize=1)
def get_embeddings():
    """Local HuggingFace embeddings (no API key, no cost)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
