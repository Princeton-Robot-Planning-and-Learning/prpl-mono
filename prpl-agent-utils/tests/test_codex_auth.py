"""Tests for isolated Codex credentials and sessions."""

import json
from pathlib import Path

import pytest

from prpl_agent_utils.codex_auth import sandbox_codex_sessions, throwaway_codex_home


def test_throwaway_codex_home_copies_only_auth(tmp_path: Path, monkeypatch) -> None:
    """Copy credentials without exposing host configuration or sessions."""
    host_home = tmp_path / "host"
    host_home.mkdir()
    (host_home / "auth.json").write_text(json.dumps({"tokens": {}}))
    (host_home / "config.toml").write_text("model = 'private'")
    (host_home / "sessions").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(host_home))

    with throwaway_codex_home() as staged:
        assert {path.name for path in staged.iterdir()} == {"auth.json"}
        assert (staged / "auth.json").stat().st_mode & 0o777 == 0o600
    assert not staged.exists()


def test_session_link_rejected(tmp_path):
    """Never clear sessions through a link to another workspace."""
    sandbox = tmp_path / "work"
    sandbox.mkdir()
    (sandbox / ".agent_sessions").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        sandbox_codex_sessions(sandbox)


def test_missing_credentials(tmp_path, monkeypatch):
    """Explain how to supply a missing host login."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="codex login"):
        with throwaway_codex_home():
            pytest.fail("unexpected login")
