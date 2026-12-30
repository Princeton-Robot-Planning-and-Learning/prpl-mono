"""Conversation boundaries and failure handling without real account access."""

import json
import re
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from prpl_agent_utils import ClaudeCLIError, ClaudeCodeClient


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


def _reply(text="ok", **extra):
    data = {
        "result": text,
        "session_id": str(uuid4()),
        "usage": {"output_tokens": 3},
        "modelUsage": {"test": {}},
        "total_cost_usd": 0.01,
        **extra,
    }
    return subprocess.CompletedProcess([], 0, json.dumps(data), "")


@pytest.fixture(name="calls")
def _calls(monkeypatch):
    """Record CLI arguments, seeding each home with a transcript marker."""
    calls = []
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake-token")

    def run(cmd, **kwargs):
        home = Path(kwargs["env"]["HOME"])
        marker = home / "marker"
        assert marker.exists() == ("--resume" in cmd)
        marker.touch()
        result = _reply()
        calls.append((cmd, kwargs, json.loads(result.stdout)["session_id"]))
        return result

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_isolated_directories_and_matching_continuations(calls, monkeypatch, tmp_path):
    """Only a follow-up can see the transcript left by its preceding turn."""
    for key in [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_PROJECT_DIR_NAME",
    ]:
        monkeypatch.setenv(key, "unrelated")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("unrelated")
    with (
        ClaudeCodeClient("test", effort="medium", max_output_tokens=100) as a,
        ClaudeCodeClient("test") as b,
    ):
        first = [_user("same")]
        reply = a.complete(first)
        assert reply.usage["output_tokens"] == 3 and reply.cost_usd == 0.01
        assert reply.model_usage == {"test": {}}
        b.complete(first)
        a.complete(first + [_assistant("ok"), _user("repair")])
        a.complete(first)
        homes = [Path(kwargs["env"]["HOME"]) for _, kwargs, _ in calls]
        assert homes[0] == homes[2] and len(set(homes)) == 3
        assert not homes[0].exists()
        cmd, kwargs, _ = calls[2]
        assert cmd[cmd.index("--resume") + 1] == calls[0][2] and "--fork-session" in cmd
        assert kwargs["input"] == "repair" and "repair" not in cmd
        assert cmd[cmd.index("--tools") + 1] == ""
        assert cmd[cmd.index("--disallowedTools") + 1] == "*"
        assert {
            "--safe-mode",
            "--strict-mcp-config",
            "--disable-slash-commands",
        } <= set(cmd)
        assert kwargs["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "100"
        for cmd, opts, _ in calls:
            env = opts["env"]
            assert "unrelated" not in env.values()
            assert opts["cwd"].parent == Path(env["HOME"]) != tmp_path
            assert Path(env["CLAUDE_CONFIG_DIR"]).parent == opts["cwd"].parent
            assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
            assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "fake-token"
    assert not any(home.exists() for home in homes)


def test_repeated_or_edited_samples_start_fresh(calls):
    """A caller may mutate the same message list between independent samples."""
    messages = [_user("first")]
    with ClaudeCodeClient("test") as client:
        client.complete(messages)
        client.complete(messages)
        messages[0]["content"] = "edited"
        client.complete(messages + [_assistant("ok"), _user("next")])
    assert len({opts["cwd"] for _, opts, _ in calls}) == 3
    assert calls[-1][1]["input"] == "USER: edited\n\nASSISTANT: ok\n\nUSER: next"


def test_custom_provider_has_no_subscription_credentials(calls):
    """The provider receives only credentials configured for that endpoint."""
    with ClaudeCodeClient(
        "test", endpoint=("http://localhost:11434", "local")
    ) as client:
        client.complete([_user("one")])
    env = calls[0][1]["env"]
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    assert env["ANTHROPIC_AUTH_TOKEN"] == "local"


@pytest.mark.parametrize(
    "status,cost,expected",
    [(500, 0, 3), (500, 0.1, 1), (500, None, 1), (401, 0, 1), (429, 0, 1)],
)
def test_only_retry_explicit_free_server_errors(monkeypatch, status, cost, expected):
    """An unknown charge or rate limit must not lead to a duplicate request."""
    attempts = []
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake")

    def run(_cmd, **kwargs):
        attempts.append(kwargs["cwd"])
        return _reply(
            "failed", is_error=True, api_error_status=status, total_cost_usd=cost
        )

    monkeypatch.setattr(subprocess, "run", run)
    with ClaudeCodeClient("test", retry_wait_min=0) as client:
        with pytest.raises(ClaudeCLIError, match="failed"):
            client.complete([_user("one")])
        assert len(attempts) == expected and not attempts[0].exists()


def test_limit_reset_retries_same_session(monkeypatch):
    """An explicit, free rate-limit rejection preserves the previous turn."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake")
    waited, commands = [], []
    results = iter(
        [
            _reply(),
            _reply(
                "Limit resets 5pm",
                is_error=True,
                api_error_status=429,
                total_cost_usd=0,
            ),
            _reply(),
        ]
    )

    def run(cmd, **_kwargs):
        commands.append(cmd)
        return next(results)

    monkeypatch.setattr(subprocess, "run", run)
    with ClaudeCodeClient("test", wait_for_reset=waited.append) as client:
        client.complete([_user("first")])
        client.complete([_user("first"), _assistant("ok"), _user("next")])
    assert waited == ["Limit resets 5pm"]
    assert "--resume" in commands[1] and commands[1] == commands[2]


def test_timeout_discards_uncertain_session(calls):
    """An expired call cannot leave a resumable turn behind."""
    with ClaudeCodeClient("test") as client:
        messages = [_user("first")]
        client.complete(messages)
        messages.extend([_assistant("ok"), _user("next")])
        with pytest.raises(subprocess.TimeoutExpired):
            client.complete(messages, timeout=0)
        client.complete(messages)
    assert "--resume" not in calls[-1][0]


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_rejects_incomplete_replies(monkeypatch, stop):
    """Truncation and refusal must not become code candidates."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _reply(stop_reason=stop))
    with ClaudeCodeClient("test") as client, pytest.raises(ClaudeCLIError):
        client.complete([_user("write code")])


def test_real_conversation_isolation(request, monkeypatch):
    """A fresh trial cannot recall another trial's random marker."""
    if not request.config.getoption("--runagents"):
        pytest.skip("Use --runagents to make three live Claude calls.")
    marker = uuid4().hex
    file_marker = uuid4().hex
    run = subprocess.run
    homes = []

    def inspect_call(cmd, *, check=False, **kwargs):
        if "-p" not in cmd or cmd[0] != "claude":
            return run(cmd, check=check, **kwargs)
        work = kwargs["cwd"]
        config = Path(kwargs["env"]["CLAUDE_CONFIG_DIR"])
        assert config.parent == work.parent != Path.home()
        if "--resume" not in cmd:
            homes.append(work.parent)
            project = re.sub("[^a-zA-Z0-9]", "-", str(work.resolve()))
            memory = config / "projects" / project / "memory"
            memory.mkdir(parents=True, exist_ok=True)
            for path in (
                work / "CLAUDE.md",
                config / "CLAUDE.md",
                memory / "MEMORY.md",
            ):
                path.write_text(file_marker, encoding="utf-8")
        result = run(cmd, check=check, **kwargs)
        requests = [
            line
            for path in (config / "projects").rglob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("type") == "api-request-blob"
        ]
        assert requests, "This CLI version did not log inspectable request blobs"
        assert all(file_marker not in line for line in requests)
        if len(homes) == 2:
            assert all(marker not in line for line in requests)
        return result

    monkeypatch.setattr(subprocess, "run", inspect_call)
    first = _user(f"The test marker is {marker}. Reply only OK.")
    probe = _user(
        "Reply with the test marker from our earlier message, or NONE if there is none."
    )
    with ClaudeCodeClient("sonnet") as a:
        response = a.complete([first])
        assert marker in a.complete([first, _assistant(response.text), probe]).text
    with ClaudeCodeClient("sonnet") as b:
        assert b.complete([probe]).text.strip() == "NONE"
    assert len(set(homes)) == 2 and not any(path.exists() for path in homes)
