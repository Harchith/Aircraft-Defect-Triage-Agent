"""Centralized application settings loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: str = "groq"  # "groq" | "openai_compatible" | "mock"
    llm_model: str = "openai/gpt-oss-20b"
    groq_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = ""
    llm_temperature: float = 0.1

    # Retrieval & Agent thresholds
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: float = 0.42
    recurrence_min_matches: int = 2
    top_k_results: int = 5
    max_agent_steps: int = 8

    # Data & Artifact paths
    data_dir: Path = Path("data")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    duckdb_path: Path = Path("data/processed/sdr.duckdb")
    faiss_index_path: Path = Path("data/processed/sdr.faiss")
    faiss_meta_path: Path = Path("data/processed/sdr_meta.parquet")
    baseline_model_path: Path = Path("data/processed/baseline_tfidf_lr.pkl")

    # Networking
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"


def get_settings() -> Settings:
    return Settings()
