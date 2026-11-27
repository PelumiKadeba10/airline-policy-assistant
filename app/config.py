"""Application settings, read from environment variables (or a local .env file)."""
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (provider chosen later; keep it configurable) ---
    llm_provider: str = ""  # e.g. "anthropic", "openai"
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")

    # --- Embeddings / vector store ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "chroma_db"
    chroma_collection: str = "airline_policy"
    data_dir: str = "data"
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 4

    # --- API ---
    # Comma-separated list of allowed CORS origins, e.g. "http://localhost:8080,https://example.com"
    allowed_origins: str = ""
    rate_limit: str = "10/minute"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
