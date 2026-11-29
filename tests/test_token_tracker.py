"""Tests for per-agent token usage tracking, USD cost estimation, and persistent ledger."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from src.tools.token_tracker import (
    TokenUsageCallback,
    estimate_usd_cost,
    format_run_token_summary,
    load_token_usage_ledger,
    record_token_usage_run,
)
from src.ui_helpers import export_workspace_backup_zip


def test_estimate_usd_cost_known_and_unknown_models() -> None:
    # gemini-3.8-flash: $0.15 / 1M input, $0.60 / 1M output
    cost = estimate_usd_cost("gemini-3.8-flash", 1_000_000, 500_000)
    assert cost == 0.45

    # Prefix matching: gpt-4o-mini must match gpt-4o-mini, NOT gpt-4o
    mini_cost = estimate_usd_cost("gpt-4o-mini-2024-07-18", 1_000_000, 0)
    assert mini_cost == 0.15

    # Unknown custom model returns None instead of guessing
    assert estimate_usd_cost("my-private-finetune-v9", 10_000, 5_000) is None


def test_callback_extraction_and_persistent_project_ledger(tmp_path: Path) -> None:
    proj_dir = tmp_path / "ws" / "tok_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)

    cb = TokenUsageCallback(default_model="gemini-3.8-flash")
    rid1, rid2 = uuid4(), uuid4()

    # 1. Modern usage_metadata path (Gemini / OpenAI / Anthropic / Z.ai)
    cb.on_chat_model_start(
        {},
        [[]],
        run_id=rid1,
        metadata={"langgraph_node": "grant_analyst"},
    )
    msg1 = AIMessage(
        content="rubric",
        usage_metadata={"input_tokens": 2000, "output_tokens": 500, "total_tokens": 2500},
        response_metadata={"model_name": "gemini-3.8-flash"},
    )
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg1)]]), run_id=rid1)

    # 2. Legacy llm_output token_usage fallback path
    cb.on_llm_start(
        {},
        ["prompt"],
        run_id=rid2,
        metadata={"langgraph_node": "lit_reviewer"},
    )
    cb.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="gaps"))]],
            llm_output={
                "token_usage": {"prompt_tokens": 3000, "completion_tokens": 1000, "total_tokens": 4000},
                "model_name": "gemini-3.8-flash",
            },
        ),
        run_id=rid2,
    )

    assert len(cb.events) == 2
    rec1 = record_token_usage_run(
        proj_dir,
        action_label="Launch Grant Analysis (Phase 1)",
        model_name="gemini-3.8-flash",
        events=cb.events,
    )
    assert rec1["input_tokens"] == 5000
    assert rec1["output_tokens"] == 1500
    assert rec1["total_tokens"] == 6500
    summary = format_run_token_summary(rec1)
    assert "6,500 total tokens" in summary
    assert "~$" in summary

    # Record a second run and verify cumulative accumulation + per-agent breakdown
    record_token_usage_run(
        proj_dir,
        action_label="Resume HITL Checkpoint",
        model_name="gemini-3.8-flash",
        events=[
            {
                "agent_node": "research_architect",
                "model_name": "gemini-3.8-flash",
                "input_tokens": 4000,
                "output_tokens": 2000,
                "total_tokens": 6000,
            }
        ],
    )
    ledger = load_token_usage_ledger(proj_dir)
    assert ledger["totals"]["input_tokens"] == 9000
    assert ledger["totals"]["output_tokens"] == 3500
    assert ledger["totals"]["total_tokens"] == 12500
    assert ledger["totals"]["llm_calls"] == 3
    assert set(ledger["by_agent"].keys()) == {"grant_analyst", "lit_reviewer", "research_architect"}
    assert len(ledger["runs"]) == 2

    # Verify token_usage.json is automatically included in Full Workspace Backup ZIP
    zip_path, _ = export_workspace_backup_zip("tok_proj", workspace_dir=tmp_path / "ws")
    import zipfile

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert "tok_proj/token_usage.json" in zf.namelist()
