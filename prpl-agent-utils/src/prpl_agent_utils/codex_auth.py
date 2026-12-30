"""Isolated Codex authentication used by experiment CLI processes."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def host_codex_home() -> Path:
    """Return the operator's Codex home."""
    return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))).expanduser()


def sandbox_codex_sessions(sandbox_dir: Path) -> Path:
    """Return the persistent session directory for one experiment sandbox."""
    sessions = sandbox_dir / ".agent_sessions" / "codex"
    if sessions.parent.is_symlink() or sessions.is_symlink():
        raise ValueError("Codex session directories must not be symlinks")
    sessions.mkdir(parents=True, exist_ok=True)
    return sessions


@contextmanager
def throwaway_codex_home() -> Iterator[Path]:
    """Yield a writable Codex home containing only copied authentication."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="prpl-codex-"))
    try:
        auth = host_codex_home() / "auth.json"
        if not auth.is_file():
            raise RuntimeError(
                f"No Codex credentials at {auth}. Run `codex login` on the host, "
                "or set CODEX_API_KEY."
            )
        copied = tmp_dir / "auth.json"
        shutil.copy2(auth, copied)
        copied.chmod(0o600)
        yield tmp_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
