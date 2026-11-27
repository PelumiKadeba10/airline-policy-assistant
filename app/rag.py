"""RAG pipeline — STUBS ONLY. Implement each function yourself.

Heavy imports (langchain, sentence-transformers, chromadb) should be done lazily inside
the functions so the API and tests start fast.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.models import AskResponse

if TYPE_CHECKING:
    from langchain_core.documents import Document


def load_documents(data_dir: str) -> list[Document]:
    """Load every policy PDF in `data_dir` into LangChain Documents (one per page).

    Each Document's metadata must keep the page number (and ideally the source filename)
    so answers can cite it later.
    """
    # TODO: use PyPDFLoader (or similar) to read PDFs from data_dir
    # TODO: make sure metadata["page"] is preserved (decide 0- vs 1-indexed for display)
    raise NotImplementedError


def split_documents(documents: list[Document]) -> list[Document]:
    """Split page-level Documents into smaller chunks suitable for embedding.

    Chunk size/overlap come from settings (chunk_size, chunk_overlap).
    """
    # TODO: use RecursiveCharacterTextSplitter with settings.chunk_size / chunk_overlap
    # TODO: verify chunks keep their page metadata
    raise NotImplementedError


def build_vectorstore(chunks: list[Document]) -> None:
    """Embed `chunks` with the configured sentence-transformers model and persist to Chroma.

    Persist to settings.chroma_dir, collection settings.chroma_collection.
    """
    # TODO: create HuggingFaceEmbeddings(model_name=settings.embedding_model)
    # TODO: build/persist the Chroma collection (decide: wipe & rebuild vs. upsert on re-ingest)
    raise NotImplementedError


def retrieve(question: str, k: int | None = None) -> list[Document]:
    """Return the top-k most relevant chunks for `question` from the persisted Chroma store."""
    # TODO: open the persisted Chroma collection with the same embedding model used at ingest
    # TODO: similarity search (consider a score threshold so off-topic questions return nothing)
    raise NotImplementedError


def generate_answer(question: str) -> AskResponse:
    """Answer `question` using ONLY retrieved policy context, and return cited sources.

    Returns an AskResponse(answer=..., sources=[Source(page=..., snippet=...)]).
    """
    # TODO: call retrieve(question)
    # TODO: if nothing relevant is found, answer that the policy doesn't cover it (no guessing)
    # TODO: build a prompt that restricts the LLM to the retrieved context only
    # TODO: instantiate the LLM from settings (llm_provider / llm_model / llm_api_key)
    # TODO: treat retrieved text and the question as untrusted (prompt-injection hardening)
    # TODO: map retrieved chunks -> Source(page, snippet)
    raise NotImplementedError
