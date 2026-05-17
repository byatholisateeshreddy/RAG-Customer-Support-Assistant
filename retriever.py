"""
retriever.py — ChromaDB Retrieval Layer
Handles embedding-based similarity search against the stored knowledge base.
"""

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from typing import List

CHROMA_DIR = "./chroma_db"
TOP_K = 4                    # Number of chunks to retrieve per query
MIN_RELEVANCE_SCORE = 0.30   # Below this → treat as "no relevant context found"


def get_vectorstore() -> Chroma:
    """Return a connected ChromaDB vectorstore (read-only)."""
    embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embedding,
        collection_name="knowledge_base",
    )


def retrieve_chunks(query: str, k: int = TOP_K) -> List[Document]:
    """
    Retrieve the top-k most relevant document chunks for a query.
    Returns an empty list if no relevant chunks are found above the threshold.
    """
    vectordb = get_vectorstore()

    # similarity_search_with_relevance_scores returns (doc, score) pairs
    results = vectordb.similarity_search_with_relevance_scores(query, k=k)

    # Filter by minimum relevance threshold
    filtered = [doc for doc, score in results if score >= MIN_RELEVANCE_SCORE]

    return filtered


def format_context(chunks: List[Document]) -> str:
    """Concatenate retrieved chunks into a single context string for the LLM."""
    if not chunks:
        return ""
    sections = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", "unknown")
        page   = chunk.metadata.get("page", "?")
        sections.append(f"[Chunk {i} | Source: {source}, Page: {page}]\n{chunk.page_content}")
    return "\n\n---\n\n".join(sections)
