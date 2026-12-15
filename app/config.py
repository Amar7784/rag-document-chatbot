"""Settings, read from environment variables or a .env file."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_THRESHOLDS = {"tfidf": 0.10, "fastembed": 0.55, "openai": 0.30}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["extractive", "openai", "anthropic", "ollama"] = "extractive"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    max_answer_tokens: int = 1024

    # Embeddings
    embedding_provider: Literal["tfidf", "fastembed", "openai"] = "tfidf"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    openai_embedding_model: str = "text-embedding-3-small"

    # Retrieval
    docs_dir: Path = Path("data/docs")
    index_dir: Path = Path("data/index")
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    similarity_threshold: float | None = None
    allow_uploads: bool = True
    max_upload_mb: int = 5
    max_pdf_pages: int = 50

    # Optional shared token for the API (Authorization: Bearer ...).
    api_token: str | None = None
    # Refuse to start without a real token (or demo mode). The Docker image turns this on.
    require_auth: bool = False

    # Public demo mode: the sample docs are shared and read-only, each visitor's uploads are
    # private to their browser tab and deleted after DEMO_SESSION_MINUTES, and requests are rate limited.
    demo_mode: bool = False
    demo_session_minutes: int = 60
    demo_max_sessions: int = 50
    demo_max_uploads: int = 3
    demo_asks_per_minute: int = 20
    demo_uploads_per_hour: int = 10

    # The header your proxy puts the visitor's address in, for the demo's per-visitor limits. Empty: use the
    # connection's own address, or Cloudflare's CF-Connecting-IP on Render (which sets RENDER=true).
    client_ip_header: str = ""
    render: bool = False

    # Optional links shown in the sidebar (handy on a hosted demo).
    project_url: str | None = None
    author_name: str | None = None
    author_url: str | None = None

    @field_validator("similarity_threshold", "openai_base_url", "openai_api_key", "anthropic_api_key",
                     "api_token", "project_url", "author_name", "author_url", mode="before")
    @classmethod
    def empty_to_none(cls, v):
        return None if v == "" else v

    @property
    def threshold(self) -> float:
        if self.similarity_threshold is not None:
            return self.similarity_threshold
        return DEFAULT_THRESHOLDS[self.embedding_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()
