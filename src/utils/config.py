"""Centralized configuration loaded from environment variables."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings backed by .env file."""

    openai_api_key: str = Field(default="")
    llm_provider: str = Field(default="ollama")
    ollama_model: str = Field(default="llama3")
    ollama_base_url: str = Field(default="http://localhost:11434")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    vector_store_path: str = Field(default="vector_store")
    model_path: str = Field(default="models")
    data_raw_path: str = Field(default="data/raw")
    data_processed_path: str = Field(default="data/processed")
    log_level: str = Field(default="INFO")

    model_config = {"env_file": str(PROJECT_ROOT / ".env"), "extra": "ignore"}

    @property
    def raw_dir(self) -> Path:
        return PROJECT_ROOT / self.data_raw_path

    @property
    def processed_dir(self) -> Path:
        return PROJECT_ROOT / self.data_processed_path

    @property
    def model_dir(self) -> Path:
        return PROJECT_ROOT / self.model_path

    @property
    def vector_dir(self) -> Path:
        return PROJECT_ROOT / self.vector_store_path


settings = Settings()
