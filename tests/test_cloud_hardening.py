"""Tests for Streamlit Community Cloud Production Hardening Pass."""

from __future__ import annotations

import io
import os
import sqlite3
import sys
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest
from streamlit.testing.v1 import AppTest

import src.ui.state_bridge as state_bridge
from src.config import PROJECT_ROOT, get_setting
from src.graph import open_graph
from src.tools.figure_generator import generate_gantt_png
from src.tools.pdf_parser import extract_text_from_pdf
from src.ui_helpers import (
    cleanup_stale_workspaces,
    export_workspace_backup_zip,
    generate_secret_project_id,
    restore_workspace_backup_zip,
    sanitize_project_id,
)
from tests.test_phase1 import _create_synthetic_grant_pdf
from tests.test_phase2 import _verified_papers
from tests.test_streamlit_ui import FullPipelineMockLLM, _FakeUpload


def test_secrets_fallback_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = types.SimpleNamespace(
        secrets={
            "GEMINI_API_KEY": "secret-gemini-key",
            "APP_INVITE_CODE": "INVITE-2026",
            "CONTACT_EMAIL": "researcher@example.edu",
        }
    )
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    # 1. When os.getenv is unset, fallback cleanly to st.secrets
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("APP_INVITE_CODE", raising=False)
    assert get_setting("GEMINI_API_KEY") == "secret-gemini-key"
    assert get_setting("APP_INVITE_CODE") == "INVITE-2026"
    assert get_setting("CONTACT_EMAIL") == "researcher@example.edu"

    # 2. os.getenv MUST take precedence over st.secrets
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-override")
    assert get_setting("GEMINI_API_KEY") == "env-gemini-override"

    # 3. Missing keys return default cleanly without raising
    assert get_setting("NON_EXISTENT_KEY_XYZ", "fallback") == "fallback"


def test_matplotlib_and_pymupdf_memory_cleanup_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify plt.close(fig) runs inside finally: even if savefig raises
    plt.close("all")
    before_figs = set(plt.get_fignums())

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Simulated disk full during savefig")

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", _boom)
    with pytest.raises(RuntimeError, match="Simulated disk full"):
        generate_gantt_png(
            [
                {
                    "task_id": "T1",
                    "phase_name": "Phase 1",
                    "task_name": "Baseline",
                    "start_month": 1,
                    "end_month": 6,
                    "linked_ro": "RO1",
                }
            ],
            12,
            tmp_path / "gantt.png",
        )
    assert set(plt.get_fignums()) == before_figs, "Matplotlib figure leaked after exception!"

    # 2. Verify doc.close() runs inside finally: on PyMuPDF error
    pdf_path = _create_synthetic_grant_pdf(tmp_path / "sample.pdf")
    closed_calls: list[bool] = []
    import pymupdf as fitz

    real_open = fitz.open

    class _TrackedDoc:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def is_encrypted(self) -> bool:
            return self._inner.is_encrypted

        def __iter__(self) -> Any:
            raise RuntimeError("Simulated page iteration error")

        def close(self) -> None:
            closed_calls.append(True)
            self._inner.close()

    monkeypatch.setattr("src.tools.pdf_parser.fitz.open", lambda p: _TrackedDoc(real_open(p)))
    with pytest.raises(RuntimeError, match="Simulated page iteration error"):
        extract_text_from_pdf(pdf_path)
    assert closed_calls == [True], "PyMuPDF Document.close() was not called in finally!"


def test_per_project_sqlite_wal_and_token_cleanup(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)

    pid = generate_secret_project_id("FRGS FinTech", "call.pdf")
    assert pid.startswith("frgs-fintech-")
    assert len(pid.split("-")[-1]) == 6

    # Path traversal defense
    assert sanitize_project_id("../../etc/passwd") == "etc_passwd"

    # Per-project WAL SQLite check
    db_file = ws / pid / "checkpoints.db"
    with open_graph(db_path=db_file, compile_pdf=False) as _:
        pass
    assert db_file.exists()
    conn = sqlite3.connect(str(db_file))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        conn.close()

    # 24h stale workspace cleanup
    stale_dir = ws / "abandoned_old_proj"
    stale_dir.mkdir(parents=True)
    stale_file = stale_dir / "ideas.md"
    stale_file.write_text("# Old", encoding="utf-8")
    old_ts = time.time() - (26 * 3600)
    os.utime(stale_file, (old_ts, old_ts))
    os.utime(stale_dir, (old_ts, old_ts))

    removed = cleanup_stale_workspaces(ws, max_age_hours=24.0)
    assert "abandoned_old_proj" in removed
    assert not stale_dir.exists()
    assert (ws / pid).exists()


def test_workspace_backup_and_restore_zip_roundtrip_and_zip_slip_guard(tmp_path: Path) -> None:
    ws_src = tmp_path / "ws_src"
    pid = "frgs-demo-a1b2c3"
    pdir = ws_src / pid
    (pdir / "figures").mkdir(parents=True, exist_ok=True)
    (pdir / "grant_rubric.json").write_text('{"grant_title": "FRGS"}', encoding="utf-8")
    (pdir / "proposal_final.md").write_text("# Final Proposal", encoding="utf-8")
    (pdir / "references.bib").write_text("@article{k1,\n  title={T}\n}\n", encoding="utf-8")
    (pdir / "proposal.tex").write_text("\\documentclass{article}", encoding="utf-8")
    (pdir / "figures" / "gantt_chart.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")

    with open_graph(db_path=pdir / "checkpoints.db", compile_pdf=False) as _:
        pass

    zip_path, zip_bytes = export_workspace_backup_zip(pid, workspace_dir=ws_src)
    assert zip_path.exists()

    # Restore into a fresh ephemeral workspace (simulating 12 months later for Phase 4!)
    ws_dst = tmp_path / "ws_dst"
    restored_id = restore_workspace_backup_zip(
        _FakeUpload(zip_path.name, zip_bytes), workspace_dir=ws_dst
    )
    assert restored_id == pid
    assert (ws_dst / pid / "grant_rubric.json").exists()
    assert (ws_dst / pid / "proposal_final.md").read_text(encoding="utf-8") == "# Final Proposal"
    assert (ws_dst / pid / "references.bib").exists()
    assert (ws_dst / pid / "proposal.tex").exists()
    assert (ws_dst / pid / "figures" / "gantt_chart.png").exists()
    assert (ws_dst / pid / "checkpoints.db").exists()

    # Zip Slip defense
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../../evil.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe path"):
        restore_workspace_backup_zip(
            _FakeUpload("evil.zip", bad_buf.getvalue()), workspace_dir=ws_dst
        )


def test_invite_code_unlock_and_secret_token_unlock_in_cloud_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("APP_MODE", "cloud")
    monkeypatch.setenv("APP_INVITE_CODE", "RESEARCH-VIP-2026")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-server-invite-key")

    mock_llm = FullPipelineMockLLM()
    captured_llms: list[Any] = []

    def _cloud_mock_opener(*, db_path: Any = None, max_phase: int = 3, llm: Any = None, **_: Any):
        captured_llms.append(llm)
        return open_graph(
            db_path=db_path,
            llm=mock_llm,
            search_fn=lambda qs, lim: _verified_papers(),
            max_phase=max_phase,
            compile_pdf=False,
        )

    monkeypatch.setattr(state_bridge, "DEFAULT_GRAPH_OPENER", _cloud_mock_opener)

    # 1. Researcher A uses APP_INVITE_CODE instead of personal BYOK key -> unlocks server Gemini key
    tab_a = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=45)
    tab_a.run()
    tab_a.text_input(key="ui_invite_code").set_value("RESEARCH-VIP-2026")
    tab_a.checkbox(key="intake_use_sample_pdf").check()
    tab_a.text_input(key="intake_domain").set_value("agrotech")
    tab_a.text_input(key="intake_custom_pid").set_value("agrotech_secret_9z8x7y")
    tab_a.button(key="btn_launch_pipeline").click()
    tab_a.run()
    assert not tab_a.exception
    assert any(obj is not None for obj in captured_llms)
    assert (ws / "agrotech_secret_9z8x7y" / "ideas.md").exists()

    # 2. Researcher opens a fresh tab & unlocks the project using the secret token
    tab_b = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30)
    tab_b.run()
    assert tab_b.session_state["my_projects"] == []
    tab_b.text_input(key="ui_unlock_token_input").set_value("agrotech_secret_9z8x7y")
    tab_b.button(key="btn_unlock_token").click()
    tab_b.run()
    assert not tab_b.exception
    assert "agrotech_secret_9z8x7y" in tab_b.session_state["my_projects"]
    assert tab_b.session_state["selected_project_id"] == "agrotech_secret_9z8x7y"
