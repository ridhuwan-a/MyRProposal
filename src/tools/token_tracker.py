"""Per-agent & per-project token usage tracking and approximate USD cost estimation."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# Approximate USD per 1,000,000 tokens: (input_per_1m, output_per_1m).
# Used strictly for user-facing estimates; unknown custom models return None.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    # Google Gemini
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.1-pro": (1.25, 10.00),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-4-carbon": (1.25, 10.00),
    "gemini-4-argon": (0.30, 1.20),
    "gemini-4-neon": (0.15, 0.60),
    "gemini-4-hydrogen": (0.10, 0.40),
    # DeepSeek
    "deepseek-flash": (0.14, 0.28),
    "deepseek-v4-flash": (0.14, 0.28),
    "deepseek-v4-pro": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    # Qwen (DashScope)
    "qwen-max": (1.60, 6.40),
    "qwen3.8-max": (1.60, 6.40),
    "qwen3.7-max": (1.60, 6.40),
    "qwen-plus": (0.40, 1.20),
    "qwen3.8-plus": (0.40, 1.20),
    "qwen3.7-plus": (0.40, 1.20),
    "qwen-flash": (0.05, 0.40),
    "qwen3.8-flash": (0.05, 0.40),
    "qwen-turbo": (0.05, 0.20),
    # Z.ai (GLM)
    "glm-5": (0.50, 2.00),
    "glm-4.7-flash": (0.10, 0.40),
    "glm-4.5": (0.35, 1.40),
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    # Anthropic Claude
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
}


def estimate_usd_cost(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> Optional[float]:
    """Return approximate USD cost for `(model_name, input_tokens, output_tokens)` or None if unknown."""
    clean = (model_name or "").strip().lower().removeprefix("models/")
    if not clean:
        return None

    matched_rates: Optional[tuple[float, float]] = None
    # Match longest prefix/key first so `gpt-4o-mini` beats `gpt-4o`
    for key in sorted(MODEL_PRICING_PER_1M_USD.keys(), key=len, reverse=True):
        if clean == key or clean.startswith(key):
            matched_rates = MODEL_PRICING_PER_1M_USD[key]
            break

    if matched_rates is None:
        return None

    in_rate, out_rate = matched_rates
    cost = (max(0, input_tokens) / 1_000_000.0) * in_rate + (
        max(0, output_tokens) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)


def _extract_usage_from_llm_result(response: LLMResult) -> tuple[int, int, int, str]:
    """Extract `(input_tokens, output_tokens, total_tokens, model_name)` from a LangChain `LLMResult`."""
    in_tok = 0
    out_tok = 0
    tot_tok = 0
    model_name = ""

    # 1. Modern LangChain `AIMessage.usage_metadata`
    for gen_list in response.generations or []:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            if msg is None:
                continue
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict):
                in_tok += int(usage.get("input_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or 0)
                tot_tok += int(usage.get("total_tokens") or 0)
            resp_meta = getattr(msg, "response_metadata", None) or {}
            if not model_name and isinstance(resp_meta, dict):
                model_name = str(
                    resp_meta.get("model_name") or resp_meta.get("model") or ""
                ).strip()
                if in_tok == 0 and out_tok == 0:
                    tu = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
                    if isinstance(tu, dict):
                        in_tok += int(
                            tu.get("prompt_tokens")
                            or tu.get("input_tokens")
                            or tu.get("prompt_token_count")
                            or 0
                        )
                        out_tok += int(
                            tu.get("completion_tokens")
                            or tu.get("output_tokens")
                            or tu.get("candidates_token_count")
                            or 0
                        )
                        tot_tok += int(tu.get("total_tokens") or tu.get("total_token_count") or 0)

    # 2. Fallback: `LLMResult.llm_output`
    if in_tok == 0 and out_tok == 0 and isinstance(response.llm_output, dict):
        tu = (
            response.llm_output.get("token_usage")
            or response.llm_output.get("usage_metadata")
            or response.llm_output.get("usage")
            or {}
        )
        if isinstance(tu, dict):
            in_tok = int(
                tu.get("prompt_tokens")
                or tu.get("input_tokens")
                or tu.get("prompt_token_count")
                or 0
            )
            out_tok = int(
                tu.get("completion_tokens")
                or tu.get("output_tokens")
                or tu.get("candidates_token_count")
                or 0
            )
            tot_tok = int(tu.get("total_tokens") or tu.get("total_token_count") or 0)
        if not model_name:
            model_name = str(
                response.llm_output.get("model_name")
                or response.llm_output.get("model")
                or ""
            ).strip()

    if tot_tok == 0 and (in_tok > 0 or out_tok > 0):
        tot_tok = in_tok + out_tok

    return in_tok, out_tok, tot_tok, model_name


class TokenUsageCallback(BaseCallbackHandler):
    """Thread-safe LangChain/LangGraph callback recording token counts per agent node."""

    def __init__(self, *, default_model: str = "") -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._run_nodes: dict[str, str] = {}
        self.default_model = default_model
        self.events: list[dict[str, Any]] = []

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        node_name = "agent"
        if isinstance(metadata, dict) and metadata.get("langgraph_node"):
            node_name = str(metadata["langgraph_node"])
        elif tags:
            node_name = str(tags[0])
        with self._lock:
            self._run_nodes[str(run_id)] = node_name

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        node_name = "agent"
        if isinstance(metadata, dict) and metadata.get("langgraph_node"):
            node_name = str(metadata["langgraph_node"])
        elif tags:
            node_name = str(tags[0])
        with self._lock:
            self._run_nodes[str(run_id)] = node_name

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        in_tok, out_tok, tot_tok, model_name = _extract_usage_from_llm_result(response)
        with self._lock:
            agent_node = self._run_nodes.pop(str(run_id), "agent")
            self.events.append(
                {
                    "agent_node": agent_node,
                    "model_name": model_name or self.default_model,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": tot_tok,
                }
            )


def empty_token_ledger() -> dict[str, Any]:
    """Return an empty persistent token usage ledger structure."""
    return {
        "totals": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "llm_calls": 0,
        },
        "by_agent": {},
        "runs": [],
    }


def load_token_usage_ledger(project_dir: Path) -> dict[str, Any]:
    """Load `workspace/<project_id>/token_usage.json` safely."""
    path = project_dir / "token_usage.json"
    if not path.exists():
        return empty_token_ledger()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "totals" in data:
            return data
    except Exception:
        pass
    return empty_token_ledger()


def record_token_usage_run(
    project_dir: Path,
    *,
    action_label: str,
    provider: str = "",
    model_name: str = "",
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Persist a completed run's token usage & estimated USD cost to `token_usage.json`."""
    ledger = load_token_usage_ledger(project_dir)

    run_in = sum(int(e.get("input_tokens") or 0) for e in events)
    run_out = sum(int(e.get("output_tokens") or 0) for e in events)
    run_tot = sum(int(e.get("total_tokens") or 0) for e in events)
    resolved_model = (
        next((str(e.get("model_name") or "") for e in events if e.get("model_name")), "")
        or model_name
    )
    run_cost = estimate_usd_cost(resolved_model, run_in, run_out)

    # Aggregate by LangGraph agent node
    by_agent: dict[str, dict[str, Any]] = ledger.setdefault("by_agent", {})
    for ev in events:
        node = str(ev.get("agent_node") or "agent")
        ev_in = int(ev.get("input_tokens") or 0)
        ev_out = int(ev.get("output_tokens") or 0)
        ev_tot = int(ev.get("total_tokens") or 0)
        ev_model = str(ev.get("model_name") or resolved_model)
        ev_cost = estimate_usd_cost(ev_model, ev_in, ev_out)

        bucket = by_agent.setdefault(
            node,
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "llm_calls": 0,
            },
        )
        bucket["input_tokens"] += ev_in
        bucket["output_tokens"] += ev_out
        bucket["total_tokens"] += ev_tot
        bucket["llm_calls"] += 1
        if ev_cost is not None:
            bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"] + ev_cost, 6)

    run_record = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "action": action_label,
        "provider": provider or "auto",
        "model": resolved_model or "unknown",
        "llm_calls": len(events),
        "input_tokens": run_in,
        "output_tokens": run_out,
        "total_tokens": run_tot,
        "estimated_cost_usd": run_cost,
    }
    ledger.setdefault("runs", []).append(run_record)

    totals = ledger["totals"]
    totals["input_tokens"] += run_in
    totals["output_tokens"] += run_out
    totals["total_tokens"] += run_tot
    totals["llm_calls"] += len(events)
    if run_cost is not None:
        totals["estimated_cost_usd"] = round(
            float(totals.get("estimated_cost_usd") or 0.0) + run_cost, 6
        )

    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "token_usage.json").write_text(
        json.dumps(ledger, indent=2),
        encoding="utf-8",
    )
    return run_record


def format_run_token_summary(run_record: dict[str, Any]) -> str:
    """Format a concise one-line token usage summary for live run logs."""
    tot = int(run_record.get("total_tokens") or 0)
    in_t = int(run_record.get("input_tokens") or 0)
    out_t = int(run_record.get("output_tokens") or 0)
    calls = int(run_record.get("llm_calls") or 0)
    cost = run_record.get("estimated_cost_usd")
    cost_str = f" | ~${cost:.4f} est." if cost is not None else ""
    return (
        f"[Token Usage] {calls} LLM call(s) | "
        f"{in_t:,} input + {out_t:,} output = {tot:,} total tokens{cost_str}"
    )
