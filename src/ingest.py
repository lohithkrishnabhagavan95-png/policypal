"""Load PDFs from data/, chunk them, embed locally, persist to a Chroma store.

Run after changing the PDFs in data/ (the Documents screen does this for you):
    python -m src.ingest
"""
import io
import os
from collections import Counter
from pathlib import Path
from threading import Lock

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.llm import ConfigError, get_embeddings

DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_store")
COLLECTION = os.getenv("CHROMA_COLLECTION", "policypal")

_index_lock = Lock()  # one change to data/ and the index at a time


def _rebuild() -> int:
    docs = PyPDFDirectoryLoader(DATA_DIR).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    # ponytail: re-embeds everything on each change; index per file if the library gets large
    load_store().reset_collection()
    if chunks:
        Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            collection_name=COLLECTION,
            persist_directory=CHROMA_DIR,
        )
    return len(chunks)


def build_store() -> int:
    """Rebuild the index from data/ and return the number of chunks."""
    if not pdf_files():
        raise ConfigError(f"No PDFs found in {DATA_DIR}/. Add some and try again.")
    with _index_lock:
        count = _rebuild()
    if not count:
        raise ConfigError("Those PDFs contain no readable text. If they are scans, run OCR first.")
    return count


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
        raise ConfigError("No documents are indexed yet. Add a PDF on the Documents screen first.")
    return store.as_retriever(search_kwargs={"k": k or int(os.getenv("RETRIEVE_K", "4"))})


# ---- The document library ------------------------------------------------------
def pdf_files() -> dict[str, Path]:
    """PDFs in data/ by file name. Lookups go through this, so a request can't reach other paths."""
    return {p.name: p for p in sorted(Path(DATA_DIR).glob("*.pdf"))}


def list_documents() -> list[dict]:
    """Every PDF in data/, with its page count and number of indexed passages (0 = not indexed)."""
    meta = load_store().get(include=["metadatas"])["metadatas"]
    passages = Counter(os.path.basename(m["source"]) for m in meta)
    pages = {os.path.basename(m["source"]): m.get("total_pages") for m in meta}
    return [
        {"name": name, "pages": pages.get(name), "passages": passages[name], "bytes": path.stat().st_size}
        for name, path in pdf_files().items()
    ]


def add_document(name: str, content: bytes) -> None:
    """Validate an uploaded PDF, save it to data/ and rebuild the index."""
    if name != os.path.basename(name) or "\\" in name or ":" in name or not name.lower().endswith(".pdf"):
        raise ValueError("Choose a file whose name ends in .pdf.")
    name = name[:-4] + ".pdf"
    try:
        has_text = any((page.extract_text() or "").strip() for page in PdfReader(io.BytesIO(content)).pages)
    except Exception as exc:  # noqa: BLE001 (pypdf raises many types on damaged or locked files)
        raise ValueError("This PDF could not be read. It may be damaged or password-protected.") from exc
    if not has_text:
        raise ValueError("This PDF has no readable text. If it is a scan, run OCR on it first.")
    with _index_lock:
        if name in pdf_files():
            raise FileExistsError(f"{name} is already in your documents. Remove it first to replace it.")
        Path(DATA_DIR).mkdir(exist_ok=True)
        (Path(DATA_DIR) / name).write_bytes(content)
        _rebuild()


def remove_document(name: str) -> None:
    """Delete a PDF from data/ and rebuild the index."""
    with _index_lock:
        pdf_files()[name].unlink()
        _rebuild()


if __name__ == "__main__":
    try:
        print(f"Indexed {build_store()} passages from {len(pdf_files())} PDF(s) into {CHROMA_DIR}/.")
    except ConfigError as exc:
        raise SystemExit(f"Error: {exc}")
