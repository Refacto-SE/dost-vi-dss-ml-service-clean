"""
Core configuration module.

Consolidated application settings using Pydantic BaseSettings.
All environment-overridable settings live here in a single source of truth.
Domain-specific structural configs (dataclasses) remain in their own modules.
"""

from pathlib import Path
from typing import List, Optional

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings.

    Loads from environment variables with optional .env file using field names.
    Consolidates app, ML, and NLP runtime settings.
    """

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent.parent / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── API Configuration ────────────────────────────────────────────────
    app_name: str = "DOST VI DSS ML Service"
    app_version: str = "0.2.1"
    debug: bool = False

    # ── API Keys and Security ────────────────────────────────────────────
    ML_SERVICE_AUTH_KEY: Optional[str] = None

    # ── CORS ─────────────────────────────────────────────────────────────
    cors_origins: list = ["*"]

    # ── File Processing ──────────────────────────────────────────────────
    allowed_file_types: list = ["pdf", "docx"]
    max_file_size_mb: int = 100

    # ── Logging ──────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── ML Data Paths ────────────────────────────────────────────────────
    model_path: str = "trained_models/"
    data_root_dir: Path = Path(__file__).resolve().parents[1] / "ml" / "data"
    test_data_subdir: str = ""

    # ── Champion-Challenger ──────────────────────────────────────────────
    champion_min_samples: int = 100
    # Challenger must beat champion by at least this factor (1.0 = must be strictly better)
    champion_metric_threshold: float = 1.0

    @property
    def project_root(self) -> Path:
        """Absolute path to the project root directory."""
        return Path(__file__).resolve().parents[2]

    @property
    def trained_models_dir(self) -> Path:
        """Absolute path to the trained_models directory."""
        return self.project_root / "trained_models"

    @property
    def csv_dir(self) -> Path:
        """Directory for all CSV outputs."""
        return self.data_root_dir / "csvs"

    @property
    def raw_data_dir(self) -> Path:
        """Directory for raw data files."""
        return self.data_root_dir / "raw" / "proposals"

    # data aspect columns used for training and processing
    EXPECTED_ASPECTS: List[str] = [
        "marketing",
        "technological",
        "financial",
        "management",
        "socio_economic",
        "environmental",
    ]

    # organizational specific features used for training and processing
    ORGANIZATIONAL_FEATURES: List[str] = [
        "profit_status",
        "organization_type",
        "enterprise_type",
        "years_operated",
        "total_workers",
        "ifund",
        "total_project_cost",
        "proponent_equity",
    ]

    # Fields eligible for LLM fallback recovery during extraction.
    RECOVERABLE_FIELDS: tuple[str, ...] = (
        "project_title",
        "proponent_name",
        "years_operated",
        "total_workers",
        "ifund",
        "total_project_cost",
        "organization_type",
        "profit_status",
        "enterprise_type",
    )

    # ── Extraction / OCR ────────────────────────────────────────────────
    ocr_force_all_pages: bool = False
    ocr_min_text_length: int = 50

    # ── NLP Pipeline Flags ───────────────────────────────────────────────
    enable_spacy: bool = False
    enable_bert: bool = True
    nlp_text_columns: List[str] = [f"{aspect}_aspect" for aspect in EXPECTED_ASPECTS]

    # ── NLP Configuration ────────────────────────────────────────────────
    spacy_model: str = "en_core_web_trf"
    spacy_batch_size: int = 25
    spacy_disable_components: List[str] = []

    # ── BERT Configuration ───────────────────────────────────────────────
    bert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    bert_batch_size: int = 32
    bert_max_seq_length: int = 512
    bert_cache_dir: Path = (
        Path(__file__).resolve().parents[2] / "trained_models" / "bert_cache"
    )
    bert_normalize_embeddings: bool = True
    bert_convert_to_numpy: bool = True
    bert_device: Optional[str] = None  # 'cpu', 'cuda', 'mps', or None (auto-detect)

    # ── Semantic Chunking ────────────────────────────────────────────────
    chunk_capacity: int = 512
    chunk_overlap: int = 50
    semantic_threshold: float = 0.5

    # ── Ollama / LLM ────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b-it-qat"  # llama3.2
    ollama_timeout: float = 120.0
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.1
    llm_prompt_truncation_length: int = 2000
    llm_max_recommendations: int = 3
    llm_max_action_items: int = 5
    llm_availability_timeout: float = 5.0
    llm_availability_ttl: float = 30.0  # seconds before re-checking Ollama reachability

    # ── LLM Extraction Fallback ──────────────────────────────────────────
    llm_extraction_fallback_enabled: bool = True
    llm_extraction_max_pages: int = 4  # pages 0-3 (inclusive)


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Uses LRU cache to avoid recreating settings on every call.
    """
    return Settings()


# Global settings instance
settings = get_settings()
