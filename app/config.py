"""Application settings, loaded from environment variables / a .env file.

Using pydantic-settings keeps configuration typed and validated in one place,
which is one of the nicer ergonomics FastAPI projects get from the Pydantic
ecosystem.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- OpenAI ---
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    # --- Chunking / retrieval ---
    chunk_size: int = 800  # target characters per chunk
    chunk_overlap: int = 150  # characters shared between adjacent chunks
    top_k: int = 4  # chunks retrieved per question

    # --- Storage ---
    data_dir: Path = Path("./data")

    @property
    def index_path(self) -> Path:
        """JSON file where the vector store is persisted."""
        return self.data_dir / "index.json"


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor. Used as a FastAPI dependency."""
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
