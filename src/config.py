"""Configuration loader (`os.getenv` -> `st.secrets` fallback) and multi-provider LLM factory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_TEMPERATURE = 0.2
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0
DEFAULT_LLM_MAX_RETRIES = 2

# Curated multi-provider model catalog surfaced in the Streamlit sidebar
CUSTOM_MODEL_SENTINEL = "Custom Model ID..."

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

QWEN_REGION_ENDPOINTS: dict[str, str] = {
    "International / Singapore (Default)": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "US (Virginia)": "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
    "Mainland China (Beijing)": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}
DEFAULT_QWEN_BASE_URL = QWEN_REGION_ENDPOINTS["International / Singapore (Default)"]

ZAI_ENDPOINTS: dict[str, str] = {
    "Standard Pay-As-You-Go (Default)": "https://api.z.ai/api/paas/v4/",
    "GLM Coding Plan": "https://api.z.ai/api/coding/paas/v4",
}
DEFAULT_ZAI_BASE_URL = ZAI_ENDPOINTS["Standard Pay-As-You-Go (Default)"]

PROVIDER_LABELS: dict[str, str] = {
    "gemini": "Google Gemini",
    "deepseek": "DeepSeek",
    "qwen": "Qwen (Alibaba DashScope)",
    "zai": "Z.ai (GLM)",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
}

PROVIDER_KEY_URLS: dict[str, str] = {
    "gemini": "https://aistudio.google.com/apikey",
    "deepseek": "https://platform.deepseek.com/api_keys",
    "qwen": "https://bailian.console.alibabacloud.com/?apiKey=1",
    "zai": "https://z.ai/manage-apikey/apikey-list",
    "openai": "https://platform.openai.com/api-keys",
    "anthropic": "https://console.anthropic.com/settings/keys",
}

# `gemini-3.8-flash` is placed FIRST as the default Google model, followed by all
# available Gemini 4, Gemini 3/3.8, Gemini 2.5, Gemini 2.0, & Gemini 1.5 models.
PROVIDER_MODEL_CATALOG: dict[str, list[str]] = {
    "gemini": [
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-argon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.5-flash",
        "gemini-3.1-pro",
        "gemini-3.1-pro-preview",
        "gemini-3.1-flash-lite",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        CUSTOM_MODEL_SENTINEL,
    ],
    "deepseek": [
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-chat",
        "deepseek-reasoner",
        CUSTOM_MODEL_SENTINEL,
    ],
    "qwen": [
        "qwen-max",
        "qwen-plus",
        "qwen-flash",
        "qwen-turbo",
        "qwen3.8-max",
        "qwen3.8-plus",
        "qwen3.8-flash",
        "qwen3.7-max",
        "qwen3.7-plus",
        CUSTOM_MODEL_SENTINEL,
    ],
    "zai": [
        "glm-5",
        "glm-5.4",
        "glm-5.3",
        "glm-5.3-flash",
        "glm-5.2",
        "glm-4.7-flash",
        "glm-4.5",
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

SEMANTIC_SCHOLAR_MAX_ATTEMPTS = 2

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_deepseek_api_key_here",
    "your_qwen_api_key_here",
    "your_zai_api_key_here",
    "your_openai_api_key_here",
    "your_anthropic_api_key_here",
}


def get_setting(name: str, default: str = "") -> str:
    """Read a setting from `os.getenv(name)` first, falling back cleanly to `st.secrets`."""
    env_val = os.getenv(name)
    if env_val is not None and str(env_val).strip():
        return str(env_val).strip()

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and name in secrets:
            sec_val = secrets[name]
            if sec_val is not None and str(sec_val).strip():
                return str(sec_val).strip()
    except Exception:
        pass

    return default


def has_local_env_key(provider: str = "gemini") -> bool:
    """Return True if a valid non-placeholder API key for `provider` exists in env or secrets."""
    p = provider.strip().lower()
    if p == "gemini":
        raw = get_setting("GEMINI_API_KEY") or get_setting("GOOGLE_API_KEY")
    elif p == "deepseek":
        raw = get_setting("DEEPSEEK_API_KEY")
    elif p == "qwen":
        raw = get_setting("DASHSCOPE_API_KEY") or get_setting("QWEN_API_KEY")
    elif p == "zai":
        raw = get_setting("ZAI_API_KEY")
    elif p == "openai":
        raw = get_setting("OPENAI_API_KEY")
    elif p == "anthropic":
        raw = get_setting("ANTHROPIC_API_KEY")
    else:
        return False
    return raw not in _PLACEHOLDER_KEYS


def get_app_invite_code() -> Optional[str]:
    """Return configured `APP_INVITE_CODE` (from env or `st.secrets`) if set."""
    code = get_setting("APP_INVITE_CODE")
    return code or None


def get_admin_passcode() -> Optional[str]:
    """Return configured `ADMIN_PASSCODE` (from env or `st.secrets`) if set."""
    code = get_setting("ADMIN_PASSCODE")
    return code or None


def get_contact_email() -> str:
    """Return configured `CONTACT_EMAIL` for Crossref Polite Pool (defaults to researcher@myproposal.local)."""
    email = get_setting("CONTACT_EMAIL", "researcher@myproposal.local")
    return email or "researcher@myproposal.local"


def fetch_google_gemini_models(api_key: Optional[str] = None) -> list[str]:
    """Query Google Generative Language API (`/v1beta/models`) for all `generateContent` Gemini models."""
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        try:
            resolved_key = get_gemini_api_key()
        except ValueError:
            return list(PROVIDER_MODEL_CATALOG["gemini"])

    discovered: list[str] = []
    resp = httpx.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        params={"key": resolved_key, "pageSize": 100},
        timeout=10.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    for item in payload.get("models") or []:
        name = str(item.get("name") or "").replace("models/", "").strip()
        methods = item.get("supportedGenerationMethods") or []
        if (
            name.startswith("gemini-")
            and "generateContent" in methods
            and "embedding" not in name
            and "tts" not in name
            and "image" not in name
        ):
            discovered.append(name)

    base_models = [m for m in PROVIDER_MODEL_CATALOG["gemini"] if m != CUSTOM_MODEL_SENTINEL]
    merged: list[str] = [DEFAULT_GEMINI_MODEL]
    for m in base_models + sorted(discovered, reverse=True):
        if m not in merged and m != CUSTOM_MODEL_SENTINEL:
            merged.append(m)
    merged.append(CUSTOM_MODEL_SENTINEL)
    return merged


def is_shared_cloud_mode() -> bool:
    """Detect whether the app is running as a shared cloud deployment vs local owner laptop."""
    mode = get_setting("APP_MODE").lower()
    if mode == "cloud":
        return True
    if mode == "local":
        return False
    if get_setting("IS_STREAMLIT_CLOUD") or Path("/mount/src").exists():
        return True
    if not ENV_FILE_PATH.exists() and not get_setting("WORKSPACE_DIR"):
        return True
    return False


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key (`os.getenv` -> `st.secrets`) or raise ValueError."""
    api_key = get_setting("GEMINI_API_KEY") or get_setting("GOOGLE_API_KEY")
    if api_key in _PLACEHOLDER_KEYS:
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Please enter your own API key (or Invite Code) in the Streamlit sidebar."
        )
    return api_key


def get_gemini_model_name() -> str:
    """Return the configured Gemini model name (defaults to gemini-3.8-flash)."""
    return get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL


def get_gemini_temperature() -> float:
    """Return the configured generation temperature."""
    raw = get_setting("GEMINI_TEMPERATURE")
    if not raw:
        return DEFAULT_GEMINI_TEMPERATURE
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_GEMINI_TEMPERATURE


def get_semantic_scholar_api_key() -> Optional[str]:
    """Return the optional Semantic Scholar API key if configured."""
    key = get_setting("SEMANTIC_SCHOLAR_API_KEY")
    return key or None


def get_openalex_api_key() -> Optional[str]:
    """Return the optional OpenAlex API key if configured."""
    key = get_setting("OPENALEX_API_KEY")
    return key or None


def get_elsevier_api_key() -> Optional[str]:
    """Return the optional Elsevier Scopus API key if configured."""
    key = get_setting("ELSEVIER_API_KEY")
    return key or None


def get_workspace_root(override_dir: Optional[str | Path] = None) -> Path:
    """Resolve and ensure the base workspace directory exists."""
    if override_dir:
        path = Path(override_dir)
    else:
        raw = get_setting("WORKSPACE_DIR", "workspace") or "workspace"
        path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_workspace(
    project_id: str, workspace_dir: Optional[str | Path] = None
) -> Path:
    """Resolve and create `workspace/<project_id>/` directory safely."""
    safe_id = project_id.strip() or "default_project"
    project_dir = get_workspace_root(workspace_dir) / safe_id
    project_dir.mkdir(parents=True, exist_ok=True)
    return project_dir


def get_project_checkpoint_db_path(
    project_id: str, workspace_dir: Optional[str | Path] = None
) -> Path:
    """Return per-project SQLite checkpoint DB path (`workspace/<project_id>/checkpoints.db`)."""
    return get_project_workspace(project_id, workspace_dir=workspace_dir) / "checkpoints.db"


def get_checkpoint_db_path() -> Path:
    """Resolve the fallback/CLI SQLite checkpoint file path and ensure its parent directory exists."""
    raw = get_setting("CHECKPOINT_DB_PATH", "workspace/checkpoints.db") or "workspace/checkpoints.db"
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class _OpenAIFunctionCallingAdapter:
    """Thin adapter around `ChatOpenAI` defaulting `with_structured_output` to `function_calling`."""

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
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_LLM_MAX_RETRIES,
    **kwargs: Any,
) -> Any:
    """Create an isolated LLM client for `gemini`, `deepseek`, `qwen`, `openai`, or `anthropic`."""
    norm_provider = (provider or "gemini").strip().lower()
    resolved_temp = temperature if temperature is not None else get_gemini_temperature()
    clean_key = (api_key or "").strip()

    if norm_provider == "gemini":
        final_key = clean_key or get_gemini_api_key()
        final_model = (model or "").strip() or DEFAULT_GEMINI_MODEL
        return ChatGoogleGenerativeAI(
            model=final_model,
            google_api_key=final_key,
            temperature=resolved_temp,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )

    if norm_provider == "deepseek":
        from langchain_openai import ChatOpenAI

        final_key = clean_key or get_setting("DEEPSEEK_API_KEY")
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "DeepSeek API key is missing. Please enter your DeepSeek API key (`sk-...`) in the sidebar."
            )
        final_model = (model or "").strip() or "deepseek-flash"
        chat = ChatOpenAI(
            model=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            base_url=(base_url or DEEPSEEK_BASE_URL).strip(),
            temperature=resolved_temp,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )
        return _OpenAIFunctionCallingAdapter(chat)

    if norm_provider == "qwen":
        from langchain_openai import ChatOpenAI

        final_key = (
            clean_key
            or get_setting("DASHSCOPE_API_KEY")
            or get_setting("QWEN_API_KEY")
        )
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "Qwen (DashScope) API key is missing. Please enter your DashScope API key (`sk-...`) in the sidebar."
            )
        final_model = (model or "").strip() or "qwen-max"
        resolved_base = (
            (base_url or get_setting("QWEN_BASE_URL") or DEFAULT_QWEN_BASE_URL).strip()
        )
        chat = ChatOpenAI(
            model=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            base_url=resolved_base,
            temperature=resolved_temp,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )
        return _OpenAIFunctionCallingAdapter(chat)

    if norm_provider == "zai":
        from langchain_openai import ChatOpenAI

        final_key = clean_key or get_setting("ZAI_API_KEY")
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "Z.ai API key is missing. Please enter your Z.ai API key in the sidebar."
            )
        final_model = (model or "").strip() or "glm-5"
        resolved_base = (
            (base_url or get_setting("ZAI_BASE_URL") or DEFAULT_ZAI_BASE_URL).strip()
        )
        chat = ChatOpenAI(
            model=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            base_url=resolved_base,
            temperature=resolved_temp,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )
        return _OpenAIFunctionCallingAdapter(chat)

    if norm_provider == "openai":
        from langchain_openai import ChatOpenAI

        final_key = clean_key or get_setting("OPENAI_API_KEY")
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "OpenAI API key is missing. Please enter your OpenAI API key (`sk-...`) in the sidebar."
            )
        final_model = (model or "").strip() or "gpt-4o"
        oai_kwargs: dict[str, Any] = dict(kwargs)
        if base_url:
            oai_kwargs["base_url"] = base_url.strip()
        chat = ChatOpenAI(
            model=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            temperature=resolved_temp,
            timeout=timeout,
            max_retries=max_retries,
            **oai_kwargs,
        )
        return _OpenAIFunctionCallingAdapter(chat)

    if norm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        final_key = clean_key or get_setting("ANTHROPIC_API_KEY")
        if final_key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "Anthropic API key is missing. Please enter your Anthropic API key (`sk-ant-...`) in the sidebar."
            )
        final_model = (model or "").strip() or "claude-sonnet-4-5"
        return ChatAnthropic(
            model_name=final_model,
            api_key=final_key,  # type: ignore[arg-type]
            temperature=resolved_temp,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )

    raise ValueError(
        f"Unsupported LLM provider '{provider}'. Choose 'gemini', 'deepseek', 'qwen', 'openai', or 'anthropic'."
    )


def get_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    *,
    provider: str = "gemini",
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Backward-compatible LLM initializer defaulting to Google Gemini (`gemini-3.8-flash`)."""
    return create_llm(
        provider=provider,
        model=model,
        api_key=api_key,
        temperature=temperature,
        **kwargs,
    )
