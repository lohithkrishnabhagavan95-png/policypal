"""Load PDFs from data/, chunk them, embed locally, persist to a Chroma store.

Run once after dropping PDFs into data/:
    python -m src.ingest
"""
import os
import sys

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from src.llm import get_embeddings

DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_store")
COLLECTION = os.getenv("CHROMA_COLLECTION", "policypal")


def build_store() -> Chroma:
    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    if not docs:
        print(f"No PDFs found in {DATA_DIR}/. Drop some .pdf files there and re-run.")
        sys.exit(1)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(chunks)} chunks. Embedding...")

    store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )
    print(f"Persisted Chroma store to {CHROMA_DIR}/ (collection '{COLLECTION}').")
    return store


def load_store() -> Chroma:
    """Open the already-built store (used by the graph at query time)."""
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def get_retriever(k: int = 4):
    return load_store().as_retriever(search_kwargs={"k": k})


if __name__ == "__main__":
    build_store()
