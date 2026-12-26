"""Provider-swappable chat model + local embeddings.

Set LLM_PROVIDER in .env to one of: groq (default), google, ollama.
Embeddings always run locally (sentence-transformers) so they are free.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()


class ConfigError(RuntimeError):
    """Setup problem the user can fix (missing key, no index). Shown without a traceback."""


def _require_key(name: str) -> str:
    key = os.getenv(name, "").strip()
    if not key or key.startswith("your_"):
        raise ConfigError(
            f"{name} is not set. Add it to .env (see .env.example), "
            "or set LLM_PROVIDER=ollama to run locally without a key."
        )
    return key


@lru_cache(maxsize=1)
def get_chat_model():
    """Return a LangChain chat model for the configured provider."""
    if PROVIDER == "groq":
        key = _require_key("GROQ_API_KEY")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0,
            max_retries=6,  # the free tier rate-limits; back off instead of failing
            api_key=key,
        )
    if PROVIDER == "google":
        key = _require_key("GOOGLE_API_KEY")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GOOGLE_MODEL", "gemini-3.8-flash"),
            temperature=0,
            google_api_key=key,
        )
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1"), temperature=0)
    raise ConfigError(f"Unknown LLM_PROVIDER {PROVIDER!r}. Use groq, google or ollama.")


def model_name() -> str:
    model = get_chat_model()
    return getattr(model, "model_name", None) or model.model.removeprefix("models/")


@lru_cache(maxsize=1)
def get_embeddings():
    """Local HuggingFace embeddings (no API key, no cost)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )


if __name__ == "__main__":
    try:
        print(f"{PROVIDER}:", get_chat_model().invoke("Reply with the single word: ready").text())
    except ConfigError as exc:
        raise SystemExit(f"Error: {exc}")
    print("embedding dimensions:", len(get_embeddings().embed_query("hello")))
