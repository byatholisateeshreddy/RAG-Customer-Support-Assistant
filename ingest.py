"""
ingest.py — PDF Knowledge Base Ingestion Pipeline
Loads a PDF, chunks it, generates embeddings, and stores in ChromaDB.
Run this ONCE before starting the chatbot.
"""

import os
from pathlib import Path

# ── Environment Variables ─────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

# ── LangChain Imports ────────────────────────────────────────────────────────
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Config ───────────────────────────────────────────────────────────────────
CHROMA_DIR = "./chroma_db"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

COLLECTION_NAME = "knowledge_base"


def ingest_pdf(pdf_path: str) -> int:
    """
    Load PDF → Chunk → Generate Embeddings → Store in ChromaDB
    Returns number of chunks stored.
    """

    path = Path(pdf_path)

    # Check file exists
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # ── STEP 1: Load PDF ────────────────────────────────────────────────────
    print(f"[1/4] Loading PDF: {path.name}")

    loader = PyPDFLoader(str(path))
    documents = loader.load()

    print(f"      → {len(documents)} pages loaded")

    # ── STEP 2: Chunk Text ──────────────────────────────────────────────────
    print("[2/4] Chunking text …")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    print(
        f"      → {len(chunks)} chunks created "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )

    # ── STEP 3: Create Embeddings ───────────────────────────────────────────
    print("[3/4] Generating embeddings and storing in ChromaDB …")

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ── STEP 4: Store in ChromaDB ───────────────────────────────────────────
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    print(f"[4/4] Persisted {len(chunks)} chunks to {CHROMA_DIR}")

    return len(chunks)


# ── Main Entry ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    import sys

    pdf = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/knowledge_base.pdf"
    )

    count = ingest_pdf(pdf)

    print(f"\n✅ Ingestion complete — {count} chunks ready for retrieval.")