FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf-cache

WORKDIR /app

# Non-root user
RUN useradd --create-home --uid 10001 appuser

# CPU-only PyTorch first. The default Linux wheel bundles several GB of CUDA libraries
# that this app never uses; the CPU build keeps the image small.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so the first request doesn't download it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app ./app
COPY scripts ./scripts
COPY static ./static
COPY data ./data

# Build the vector store at image build time from the PDFs in data/.
# (Needs no API key; only the embedding model.) Re-deploy to pick up PDF changes.
RUN python -m scripts.ingest

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
# --proxy-headers: behind Fly's proxy, use the real client IP (for rate limiting) from
# X-Forwarded-For. "*" is safe here because only Fly's proxy can reach the container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
