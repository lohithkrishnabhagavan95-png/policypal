"""Load PDFs from data/, chunk them, embed locally, persist to a Chroma store.

Run once after dropping PDFs into data/:
    python -m src.ingest
"""
import os
import sys

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from src.llm import ConfigError, get_embeddings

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
    if not chunks:
        print("Those PDFs contain no extractable text (scanned images?). Run OCR on them first.")
        sys.exit(1)
    print(f"Loaded {len(docs)} pages -> {len(chunks)} chunks. Embedding...")

    load_store().reset_collection()  # rebuild from scratch, so re-running never duplicates chunks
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


def get_retriever(k: int | None = None):
    store = load_store()
    if not store.get(limit=1)["ids"]:
        raise ConfigError(f"No documents indexed. Add PDFs to {DATA_DIR}/, run: python -m src.ingest")
    return store.as_retriever(search_kwargs={"k": k or int(os.getenv("RETRIEVE_K", "4"))})


if __name__ == "__main__":
    build_store()
