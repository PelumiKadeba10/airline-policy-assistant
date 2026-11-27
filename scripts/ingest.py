"""Build the Chroma vector store from the PDFs in data/.

Run from the project root:  python -m scripts.ingest
"""
import logging

from app import rag
from app.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ingest")


def main() -> None:
    settings = get_settings()

    logger.info("Loading documents from %s", settings.data_dir)
    documents = rag.load_documents(settings.data_dir)
    logger.info("Loaded %d page(s)", len(documents))

    chunks = rag.split_documents(documents)
    logger.info("Split into %d chunk(s)", len(chunks))

    rag.build_vectorstore(chunks)
    logger.info("Vector store written to %s", settings.chroma_dir)


if __name__ == "__main__":
    main()
