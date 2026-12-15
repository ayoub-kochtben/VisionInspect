"""Configuration centralisée (lue depuis l'environnement / `.env`)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
# Ollama (local) : un modèle de vision pour décrire l'image, un modèle texte pour le reste
DEFAULT_OLLAMA_VLM_MODEL = "qwen2.5vl:3b"
DEFAULT_OLLAMA_LLM_MODEL = "qwen2.5:7b"


class Settings(BaseSettings):
    """Paramètres de l'application. Les chemins relatifs sont résolus depuis `backend/`."""

    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM / VLM
    use_mock_llm: bool = True
    # Fournisseur utilisé quand use_mock_llm=false : API Claude ou modèles locaux Ollama
    llm_provider: Literal["claude", "ollama"] = "claude"
    anthropic_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_s: float = Field(default=300.0, gt=0.0)
    # Vides = valeur par défaut du fournisseur choisi
    vlm_model: str = ""
    llm_model: str = ""

    # Vision
    yolo_weights_path: str = "models/best.pt"
    yolo_conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_image_side: int = 1280
    # Si le détecteur ne trouve rien, demander au VLM de localiser les dégradations
    # (Ollama / Qwen2.5-VL uniquement ; sans effet en mode simulé ou avec Claude)
    vlm_fallback_detection: bool = True

    # RAG
    vectorstore: Literal["chroma", "faiss", "memory"] = "chroma"
    vectorstore_path: str = "data/vectorstore"
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    embedding_backend: Literal["auto", "sentence-transformers", "hash"] = "auto"
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    docs_path: str = "data/docs"

    # Classification
    severity_rules_path: str = "config/severity_rules.yaml"

    # Orchestration / API
    max_eval_retries: int = Field(default=2, ge=0, le=5)
    max_upload_mb: int = Field(default=10, ge=1, le=100)
    database_url: str = "sqlite:///./data/visioninspect.db"
    upload_dir: str = "data/uploads"
    output_dir: str = "data/outputs"
    cors_origins: str = "http://localhost:4200,http://localhost:8080"
    auto_ingest_docs: bool = True

    # Vidéo (phase 9)
    video_frames_per_second: float = Field(default=1.0, gt=0.0, le=10.0)
    video_max_frames: int = Field(default=12, ge=1, le=120)
    max_video_upload_mb: int = Field(default=100, ge=1, le=1000)

    @model_validator(mode="after")
    def _default_models(self) -> Settings:
        if self.llm_provider == "ollama":
            defaults = (DEFAULT_OLLAMA_VLM_MODEL, DEFAULT_OLLAMA_LLM_MODEL)
        else:
            defaults = (DEFAULT_CLAUDE_MODEL, DEFAULT_CLAUDE_MODEL)
        self.vlm_model = self.vlm_model.strip() or defaults[0]
        self.llm_model = self.llm_model.strip() or defaults[1]
        return self

    @field_validator("anthropic_api_key")
    @classmethod
    def _empty_key_is_none(cls, value: str | None) -> str | None:
        return value or None

    def resolve(self, path: str) -> Path:
        """Résout un chemin relatif par rapport au dossier `backend/`."""
        candidate = Path(path)
        return candidate if candidate.is_absolute() else BACKEND_DIR / candidate

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_database_url(self) -> str:
        """Rend absolu le chemin SQLite relatif (`sqlite:///./x.db`)."""
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix):
            raw = self.database_url[len(prefix) :]
            if raw != ":memory:" and not Path(raw).is_absolute():
                return prefix + (BACKEND_DIR / raw).resolve().as_posix()
        return self.database_url

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
