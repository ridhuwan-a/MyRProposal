"""Configuration loader and Gemini LLM initializer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_TEMPERATURE = 0.2

# Literature search 2-strike fallback configuration:
# Attempt Semantic Scholar up to 2 times per query; on HTTP 429/5xx, timeout,
# network error, or 0 valid papers with abstracts, automatically switch to OpenAlex.
SEMANTIC_SCHOLAR_MAX_ATTEMPTS = 2


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key or raise a descriptive ValueError."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Please configure a valid key in your .env file."
        )
    return api_key


def get_gemini_model_name() -> str:
    """Return the configured Gemini model name (defaults to gemini-3.8-flash)."""
    return (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()


def get_gemini_temperature() -> float:
    """Return the configured generation temperature."""
    raw = (os.getenv("GEMINI_TEMPERATURE") or "").strip()
    if not raw:
        return DEFAULT_GEMINI_TEMPERATURE
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_GEMINI_TEMPERATURE


def get_semantic_scholar_api_key() -> Optional[str]:
    """Return the optional Semantic Scholar API key if configured."""
    key = (os.getenv("SEMANTIC_SCHOLAR_API_KEY") or "").strip()
    return key or None


def get_openalex_api_key() -> Optional[str]:
    """Return the optional OpenAlex API key if non-empty in .env."""
    key = (os.getenv("OPENALEX_API_KEY") or "").strip()
    return key or None


def get_workspace_root(override_dir: Optional[str | Path] = None) -> Path:
    """Resolve and ensure the base workspace directory exists."""
    if override_dir:
        path = Path(override_dir)
    else:
        raw = (os.getenv("WORKSPACE_DIR") or "workspace").strip()
        path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_workspace(
    project_id: str, workspace_dir: Optional[str | Path] = None
) -> Path:
    """Resolve and create workspace/<project_id>/ directory."""
    safe_id = project_id.strip() or "default_project"
    project_dir = get_workspace_root(workspace_dir) / safe_id
    project_dir.mkdir(parents=True, exist_ok=True)
    return project_dir


def get_checkpoint_db_path() -> Path:
    """Resolve the SQLite checkpoint file path and ensure its parent directory exists."""
    raw = (os.getenv("CHECKPOINT_DB_PATH") or "workspace/checkpoints.db").strip()
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    **kwargs: Any,
) -> ChatGoogleGenerativeAI:
    """Initialize and return a ChatGoogleGenerativeAI model instance."""
    api_key = get_gemini_api_key()
    resolved_model = model or get_gemini_model_name()
    resolved_temp = temperature if temperature is not None else get_gemini_temperature()

    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=api_key,
        temperature=resolved_temp,
        **kwargs,
    )
