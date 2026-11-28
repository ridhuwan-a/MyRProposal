"""Configuration loader and multi-provider LLM initializer (Gemini, OpenAI, Anthropic)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_TEMPERATURE = 0.2

# Curated multi-provider model catalog surfaced in the Streamlit sidebar
CUSTOM_MODEL_SENTINEL = "Custom Model ID..."

PROVIDER_LABELS: dict[str, str] = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
}

PROVIDER_KEY_URLS: dict[str, str] = {
    "gemini": "https://aistudio.google.com/apikey",
    "openai": "https://platform.openai.com/api-keys",
    "anthropic": "https://console.anthropic.com/settings/keys",
}

PROVIDER_MODEL_CATALOG: dict[str, list[str]] = {
    "gemini": [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3.8-flash",
        "gemini-2.0-flash",
        CUSTOM_MODEL_SENTINEL,
    ],
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        CUSTOM_MODEL_SENTINEL,
    ],
    "anthropic": [
        "claude-sonnet-4-5",
        "claude-3-7-sonnet-latest",
        "claude-3-5-haiku-latest",
        CUSTOM_MODEL_SENTINEL,
    ],
}

# Literature search 2-strike fallback configuration:
# Attempt Semantic Scholar up to 2 times per query; on HTTP 429/5xx, timeout,
# network error, or 0 valid papers with abstracts, automatically switch to OpenAlex.
SEMANTIC_SCHOLAR_MAX_ATTEMPTS = 2

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_openai_api_key_here",
    "your_anthropic_api_key_here",
}


def has_local_env_key(provider: str = "gemini") -> bool:
    """Return True if a valid non-placeholder API key for `provider` exists in the local environment."""
    p = provider.strip().lower()
    if p == "gemini":
        raw = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    elif p == "openai":
        raw = (os.getenv("OPENAI_API_KEY") or "").strip()
    elif p == "anthropic":
        raw = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    else:
        return False
    return raw not in _PLACEHOLDER_KEYS


def is_shared_cloud_mode() -> bool:
    """Detect whether the app is running as a shared cloud deployment vs local owner laptop.

    Returns True when:
      - `APP_MODE=cloud` is set, OR
      - Streamlit Community Cloud environment markers exist (`/mount/src` or `IS_STREAMLIT_CLOUD`), OR
      - No local `.env` file exists on disk (since `.env` is gitignored on cloud deployments)
        AND `WORKSPACE_DIR` was not explicitly overridden by local CLI/tests.
    """
    mode = (os.getenv("APP_MODE") or "").strip().lower()
    if mode == "cloud":
        return True
    if mode == "local":
        return False
    if os.getenv("IS_STREAMLIT_CLOUD") or Path("/mount/src").exists():
        return True
    if not ENV_FILE_PATH.exists() and not os.getenv("WORKSPACE_DIR"):
        return True
    return False


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key or raise a descriptive ValueError."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if api_key in _PLACEHOLDER_KEYS:
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Please enter your API key in the Streamlit sidebar (or configure .env locally)."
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


class _OpenAIFunctionCallingAdapter:
    """Thin adapter around `ChatOpenAI` defaulting `with_structured_output` to `function_calling`.

    OpenAI's strict `json_schema` mode rejects Pydantic models containing optional defaults
    or arbitrary dict fields, whereas `function_calling` supports all Pydantic v2 schemas
    identically to Gemini and Anthropic tool calling.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("method", "function_calling")
        return self._inner.with_structured_output(schema, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def create_llm(
    *,
    provider: str = "gemini",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    **kwargs: Any,
) -> Any:
    """Create an isolated LLM client for `gemini`, `openai`, or `anthropic` without mutating `os.environ`."""
    norm_provider = (provider or "gemini").strip().lower()
    resolved_temp = temperature if temperature is not None else get_gemini_temperature()
    clean_key = (api_key or "").strip()

    if norm_provider == "gemini":
        final_key = clean_key or get_gemini_api_key()
        final_model = (model or "").strip() or get_gemini_model_name()
        return ChatGoogleGenerativeAI(
            model=final_model,
            google_api_key=final_key,
            temperature=resolved_temp,
            **kwargs,
        )

    if norm_provider == "openai":
        from langchain_openai import ChatOpenAI

        final_key = clean_key or (os.getenv("OPENAI_API_KEY") or "").strip()
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "OpenAI API key is missing. Please enter your OpenAI API key (`sk-...`) in the sidebar."
            )
        final_model = (model or "").strip() or "gpt-4o"
        chat = ChatOpenAI(
            model=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            temperature=resolved_temp,
            **kwargs,
        )
        return _OpenAIFunctionCallingAdapter(chat)

    if norm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        final_key = clean_key or (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "Anthropic API key is missing. Please enter your Anthropic API key (`sk-ant-...`) in the sidebar."
            )
        final_model = (model or "").strip() or "claude-sonnet-4-5"
        return ChatAnthropic(
            model_name=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            temperature=resolved_temp,
            **kwargs,
        )

    raise ValueError(
        f"Unsupported LLM provider '{provider}'. Choose 'gemini', 'openai', or 'anthropic'."
    )


def get_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    *,
    provider: str = "gemini",
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Backward-compatible LLM initializer defaulting to Google Gemini."""
    return create_llm(
        provider=provider,
        model=model,
        api_key=api_key,
        temperature=temperature,
        **kwargs,
    )
