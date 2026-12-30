"""Offline tests for Codex CLI accounting and container isolation."""

import json
import os
import sys
from pathlib import Path

import pytest

from prpl_agent_utils import CodexAgent, CodexPricing
from prpl_agent_utils.codex import _Ledger

_DOCKER = r"""
import json, sys, os, time, uuid
from pathlib import Path

args = sys.argv[1:]
log = Path(__file__).with_name("invocations")
with log.open("a") as output:
    print(json.dumps(args),file=output)
if args[0] == "rm":
    sys.exit(0)
assert args[:2] == ["run","--rm"]
assert "-i" in args
def mount(target):
    src, = [a.split(":")[0] for a in args if a.endswith(":"+target)]
    return Path(src)
home = mount("/home/node/.codex")
sessions = mount("/home/node/.codex/sessions")
work = mount("/sandbox")
assert [x.name for x in home.iterdir()] == ["auth.json"]
assert (home / "auth.json").stat().st_mode & 0o777 == 0o600
assert home != Path(os.environ["CODEX_HOME"])
assert "host-only" not in (home / "auth.json").read_text()
(home / "auth.json").write_text("changed")
assert f"{work}/.git:/sandbox/.git:ro" in args
assert not (work/".claude").exists()
assert "--no-read-memories" in args or "resume" in args
assert "--ignore-user-config" in args and "--last" not in args
assert args[args.index("--web-search")+1]=="disabled"
assert "memories" in args and "apps" in args and "plugins" in args
assert not any("KEY" in a or "TOKEN" in a for a in args)
assert "chatgpt.com" in next(a for a in args if a.startswith("PRPL_AGENT_FIREWALL_EXTRA_DOMAINS="))
prompt = sys.stdin.read()
if prompt == "error":
    print(json.dumps({"type":"turn.failed","error":{"message":"usage limit"}}))
    sys.exit(1)
thread = args[-2] if "resume" in args else str(uuid.uuid4())
file = sessions/(thread+".jsonl")
assert file.exists() == ("resume" in args)
if prompt == "wrong":
    thread = "different"
print("Firewall initialized")
print(json.dumps({"type":"thread.started","thread_id":thread}),flush=True)
if prompt == "timeout":
    time.sleep(60)
usage = {"input_tokens":100,"cached_input_tokens":60,"output_tokens":10}
event = {"type":"token_usage_record","payload":{"model":"gpt-6-astra","usage":usage,"response_id":str(uuid.uuid4())}}
if prompt != "missing":
    with file.open("a") as f:
        print(json.dumps(event),file=f)
        print(json.dumps(event),file=f)
(work / "created.txt").write_text(prompt)
if prompt == "budget":
    time.sleep(60)
print(json.dumps({"type":"item.completed","item":{"type":"command_execution"}}))
print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"intermediate"}}))
print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"done"}}))
print(json.dumps({"type":"turn.completed","usage":{"input_tokens":9999}}))
"""


@pytest.fixture(name="fake_docker")
def _fake_docker(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    (home / "auth.json").write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"access_token": "fake", "refresh_token": "host-only"},
            }
        )
    )
    (home / "AGENTS.md").write_text("prior instructions")
    (home / "config.toml").write_text("prior config")
    (home / "sessions").mkdir()
    (home / "memories").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    exe = tmp_path / "docker"
    exe.write_text(f"#!{sys.executable}\n" + _DOCKER)
    exe.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return tmp_path / "invocations"


def test_resume_isolation_and_reset(tmp_path, fake_docker):
    """Resume by ID, with per-query usage and no profile or cross-trial memory."""
    work = tmp_path / "sandbox"
    source = tmp_path / "data"
    source.write_text("original")
    agent = CodexAgent(work, init_files={"data.txt": source}, system_prompt="Test mode")
    assert agent.get_id() == "codex-gpt-6-astra"
    first = agent.query("first\nline")
    assert (work / "created.txt").read_text() == "first\nline"
    assert (work / "data.txt").read_text() == "original"
    second = agent.query("second")
    for reply in (first, second):
        assert reply.text == "done"
        assert reply.metadata["thread_id"] == first.metadata["thread_id"]
        assert reply.metadata["num_turns"] == reply.metadata["num_tool_calls"] == 1
        assert reply.metadata["total_cost_usd"] == pytest.approx(0.00096)
    other = CodexAgent(tmp_path / "other")
    assert other.query("isolated").metadata["thread_id"] != first.metadata["thread_id"]
    other.reset()
    agent.reset()
    assert (work / "created.txt").read_text() == "second"
    assert agent.query("new").metadata["thread_id"] != first.metadata["thread_id"]
    agent.reset()
    assert (
        json.loads((tmp_path / "profile" / "auth.json").read_text())["auth_mode"]
        == "chatgpt"
    )
    calls = [json.loads(x) for x in fake_docker.read_text().splitlines()]
    assert len(calls) == 4 and "resume" in calls[1]
    assert 'developer_instructions="Test mode"' in calls[0]
    for args in calls:
        for mount in args:
            if ":/home/node/.codex" in mount:
                assert not Path(mount.split(":")[0]).exists()


def test_abort_and_recovery(tmp_path, fake_docker):
    """A timeout or budget stop removes only its own container and resets state."""
    for prompt in ("timeout", "budget"):
        agent = CodexAgent(
            tmp_path / prompt, timeout=2, max_budget_usd_per_query=0.0001
        )
        if prompt == "timeout":
            with pytest.raises(TimeoutError):
                agent.query(prompt)
        else:
            result = agent.query(prompt)
            assert result.metadata["stop_reason"] == "budget"
            assert result.metadata["is_error"]
            assert (agent.sandbox_dir / "created.txt").read_text() == prompt
        start, stop = map(json.loads, fake_docker.read_text().splitlines()[-2:])
        assert stop == ["rm", "-f", start[start.index("--name") + 1]]
        agent.reset()


def test_resumed_budget(tmp_path, fake_docker):
    """Budget enforcement counts only responses to the current prompt."""
    agent = CodexAgent(tmp_path / "work", max_budget_usd_per_query=0.001)
    for _ in range(2):
        reply = agent.query("ok")
        assert not reply.metadata["is_error"]
    assert "resume" in json.loads(fake_docker.read_text().splitlines()[-1])
    agent.reset()


def test_incomplete_reply(tmp_path, fake_docker):
    """A query with no usage, a failed turn, or an unexpected thread fails."""
    agent = CodexAgent(tmp_path / "sandbox")
    for prompt, error in [("missing", "token usage"), ("error", "usage limit")]:
        with pytest.raises(RuntimeError, match=error):
            agent.query(prompt)
    agent.query("ok")
    with pytest.raises(RuntimeError, match="wrong thread"):
        agent.query("wrong")
    agent.query("fresh")
    assert "resume" not in json.loads(fake_docker.read_text().splitlines()[-1])
    agent.reset()


def test_missing_login(tmp_path, fake_docker):
    """Do not silently use API credits if the ChatGPT login is missing."""
    (tmp_path / "profile" / "auth.json").unlink()
    with pytest.raises(RuntimeError, match="codex login"):
        CodexAgent(tmp_path / "sandbox").query("query")
    (tmp_path / "profile" / "auth.json").write_text(
        json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "fake"})
    )
    with pytest.raises(RuntimeError, match="ChatGPT"):
        CodexAgent(tmp_path / "sandbox").query("query")
    assert not fake_docker.exists()


def test_ledger(tmp_path):
    """Read complete lines once and detect partial, conflicting or lost records."""
    ledger = _Ledger(tmp_path, "astra")
    path = tmp_path / "rollout.jsonl"
    usage = {"input_tokens": 100, "cached_input_tokens": 90, "output_tokens": 7}
    event = {
        "type": "token_usage_record",
        "payload": {"model": "astra", "usage": usage, "response_id": "a"},
    }
    path.write_text(json.dumps(event))
    ledger.update()
    assert not ledger.responses
    with pytest.raises(ValueError, match="Incomplete"):
        ledger.update(final=True)
    with path.open("a") as f:
        f.write("\n")
    ledger.update()
    assert ledger.usage(set()) == usage
    assert ledger.usage({"a"})["input_tokens"] == 0
    usage["output_tokens"] = 9
    with path.open("a") as f:
        print(json.dumps(event), file=f)
    with pytest.raises(ValueError, match="Conflicting"):
        ledger.update()
    path.write_text("")
    with pytest.raises(ValueError, match="truncated"):
        ledger.update()
    path.unlink()
    with pytest.raises(ValueError, match="disappeared"):
        ledger.update()


def test_pricing_and_limits(tmp_path):
    """Reject misconfigured bounds before starting a container."""
    with pytest.raises(ValueError):
        CodexPricing(input=-1)
    with pytest.raises(ValueError):
        CodexAgent(tmp_path, timeout=0)
    with pytest.raises(ValueError):
        CodexAgent(tmp_path, max_budget_usd_per_query=float("nan"))
