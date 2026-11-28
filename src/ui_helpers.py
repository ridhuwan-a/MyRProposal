"""Cloud-hardening UI helpers: secret project tokens, 24h cleanup, and full workspace ZIP backup/restore."""

from __future__ import annotations

import io
import os
import re
import secrets
import shutil
import sqlite3
import string
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

from src.config import get_project_workspace, get_workspace_root

_TOKEN_ALPHABET = string.ascii_lowercase + string.digits
_BACKUP_EXTENSIONS = {".json", ".md", ".bib", ".tex", ".docx", ".pdf", ".png", ".mmd", ".db", ".csv", ".txt"}


def sanitize_project_id(raw_id: str) -> str:
    """Strip path traversal characters (`..`, `/`, `\\`) and unsafe symbols from a project ID."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw_id or "").strip()).strip("_-")
    cleaned = re.sub(r"_{2,}", "_", cleaned)
    return cleaned[:64] or "grant_project"


def generate_secret_project_id(domain: str, pdf_filename: str = "") -> str:
    """Generate a URL-safe, unguessable project ID like `frgs-fintech-9x4k2m`."""
    base = (domain or "").strip() or Path(pdf_filename).stem or "grant_project"
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")[:24].rstrip("-") or "grant"
    token = "".join(secrets.choice(_TOKEN_ALPHABET) for _ in range(6))
    return f"{slug}-{token}"


def cleanup_stale_workspaces(
    workspace_dir: Optional[str | Path] = None,
    *,
    max_age_hours: float = 24.0,
) -> list[str]:
    """Delete abandoned `workspace/` project folders older than `max_age_hours` (keeps `.gitkeep`)."""
    ws_root = get_workspace_root(workspace_dir)
    cutoff = time.time() - (max_age_hours * 3600.0)
    removed: list[str] = []

    for child in ws_root.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            mtimes = [f.stat().st_mtime for f in child.rglob("*") if f.is_file()]
            latest = max(mtimes) if mtimes else child.stat().st_mtime
            if latest < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed.append(child.name)
        except OSError:
            continue
    return removed


def _checkpoint_wal_if_exists(db_file: Path) -> None:
    """Flush SQLite WAL frames into the main `.db` file before zipping so backups are self-contained."""
    if not db_file.exists():
        return
    try:
        conn = sqlite3.connect(str(db_file), timeout=10.0)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()
    except Exception:
        pass


def export_workspace_backup_zip(
    project_id: str,
    *,
    workspace_dir: Optional[str | Path] = None,
) -> tuple[Path, bytes]:
    """Package all project artifacts (`.json`, `.md`, `.bib`, `.tex`, `.docx`, `.pdf`, `figures/*.png`, & `checkpoints.db`) into a ZIP."""
    safe_id = sanitize_project_id(project_id)
    proj_dir = get_project_workspace(safe_id, workspace_dir=workspace_dir)
    _checkpoint_wal_if_exists(proj_dir / "checkpoints.db")

    zip_path = proj_dir / f"{safe_id}_workspace_backup.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(proj_dir.rglob("*")):
            if not item.is_file():
                continue
            if item.name.endswith("_workspace_backup.zip"):
                continue
            if item.name.endswith((".db-wal", ".db-shm")):
                continue
            if item.suffix.lower() not in _BACKUP_EXTENSIONS:
                continue
            rel = item.relative_to(proj_dir).as_posix()
            zf.write(item, arcname=f"{safe_id}/{rel}")

    data = buf.getvalue()
    zip_path.write_bytes(data)
    return zip_path, data


def restore_workspace_backup_zip(
    uploaded_zip: Any,
    *,
    workspace_dir: Optional[str | Path] = None,
) -> str:
    """Safely extract a workspace backup `.zip` (guarding against Zip Slip) and return `project_id`."""
    raw_bytes = (
        uploaded_zip.getvalue()
        if hasattr(uploaded_zip, "getvalue")
        else Path(uploaded_zip).read_bytes()
    )

    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if not members:
            raise ValueError("Uploaded workspace backup ZIP is empty.")

        # Detect whether all files share a single top-level `<project_id>/...` folder
        first_parts = {
            Path(m.filename).parts[0]
            for m in members
            if Path(m.filename).parts and not Path(m.filename).is_absolute()
        }
        strip_prefix = False
        if len(first_parts) == 1:
            candidate_root = next(iter(first_parts))
            if any(len(Path(m.filename).parts) > 1 for m in members):
                project_id = sanitize_project_id(candidate_root)
                strip_prefix = True
            else:
                project_id = generate_secret_project_id("restored")
        else:
            zip_name = getattr(uploaded_zip, "name", "restored_project.zip")
            project_id = sanitize_project_id(
                Path(zip_name).stem.replace("_workspace_backup", "")
            )

        proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
        proj_root_resolved = proj_dir.resolve()

        for info in members:
            rel_path = Path(info.filename)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Unsafe path detected in backup ZIP: {info.filename}")
            if strip_prefix:
                rel_parts = rel_path.parts[1:]
                if not rel_parts:
                    continue
                rel_path = Path(*rel_parts)

            dest = (proj_dir / rel_path).resolve()
            if proj_root_resolved not in dest.parents and dest != proj_root_resolved:
                raise ValueError(f"Blocked Zip Slip path: {info.filename}")

            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)

            # Refresh mtime so 24h stale cleanup does not immediately purge restored projects
            now = time.time()
            os.utime(dest, (now, now))

    return project_id
