"""Application configuration, paths, model names, and runtime thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Centralized settings populated from environment variables with safe local defaults."""

    APP_NAME: str = "AI Conversational Intelligence & Agentic Customer Support Platform"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")

    # Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    KNOWLEDGE_BASE_DIR: Path = BASE_DIR / "data" / "knowledge_base"
    INTENT_TRAINING_CSV: Path = BASE_DIR / "data" / "intent_training.csv"
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    INTENT_MODEL_PATH: Path = BASE_DIR / "artifacts" / "intent_router.joblib"
    FAISS_INDEX_PATH: Path = BASE_DIR / "artifacts" / "kb_faiss.index"
    FAISS_METADATA_PATH: Path = BASE_DIR / "artifacts" / "kb_metadata.json"
    EMBEDDING_FALLBACK_PATH: Path = BASE_DIR / "artifacts" / "kb_tfidf_fallback.joblib"

    # Database (SQLite by default; supports PostgreSQL URL via DATABASE_URL)
    DATABASE_URL: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'support_platform.db').as_posix()}"
        )
    )

    # NLP & Embedding Models
    EMBEDDING_MODEL_NAME: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    )
    DEFAULT_CLUSTERS: int = field(default_factory=lambda: int(os.getenv("DEFAULT_CLUSTERS", "5")))
    RAG_CHUNK_SIZE: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "500")))
    RAG_CHUNK_OVERLAP: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP", "80")))
    RAG_TOP_K: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "3")))

    # Thresholds & Business Rules
    INTENT_CONFIDENCE_THRESHOLD: float = field(
        default_factory=lambda: float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.35"))
    )
    RAG_MIN_SCORE: float = field(default_factory=lambda: float(os.getenv("RAG_MIN_SCORE", "0.20")))
    REFUND_WINDOW_DAYS: int = 30
    STORE_CREDIT_WINDOW_DAYS: int = 45
    HIGH_VALUE_REFUND_THRESHOLD: float = 500.0

    # Optional LLM settings (zero-key local fallback is active when OPENAI_API_KEY is unset)
    OPENAI_API_KEY: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or None)
    OPENAI_MODEL: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    OPENAI_TIMEOUT_SECONDS: float = field(
        default_factory=lambda: float(os.getenv("OPENAI_TIMEOUT_SECONDS", "20.0"))
    )

    # CORS
    CORS_ORIGINS: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "*").split(",")
            if origin.strip()
        )
    )

    def ensure_directories(self) -> None:
        """Create required local data and artifact directories."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


INTENT_TO_QUEUE: dict[str, str] = {
    "order_status": "orders",
    "shipping_delivery": "orders",
    "refund_request": "billing",
    "billing_payment": "billing",
    "technical_issue": "technical",
    "account_access": "technical",
    "general_inquiry": "general",
    "human_escalation": "human_escalation",
}

settings = Settings()
settings.ensure_directories()
