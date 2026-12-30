"""Robocode's budget integration scenarios with a deterministic CLI.

By default a local stand-in handles Docker's mounts. Set PRPL_AGENT_TEST_IMAGE to also
exercise the real Docker entrypoint, strict firewall and cleanup.
"""

import json
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from prpl_agent_utils import CodexAgent, CodexPricing, codex_runner, rate_limit
from prpl_agent_utils.codex import CodexBackend
from prpl_agent_utils.codex_types import SandboxConfig
from prpl_agent_utils.rate_limit import run_with_rate_limit_retry
from prpl_agent_utils.sandbox import DEFAULT_DOCKER_IMAGE, setup_sandbox_dir

POLICY = "def score():\n    return 1\n"

_FAKE_DOCKER = r"""
import os,sys
from pathlib import Path

args = sys.argv[1:]
if args[0] == "rm":
    sys.exit(0)
assert args[:2] == ["run", "--rm"]
assert "-i" in args and "CODEX_API_KEY" in args and "fake-test-key" not in args
assert "--ignore-user-config" in args
assert "PRPL_AGENT_FIREWALL_STRICT=1" in args
assert "--no-subagents" not in args
def mount(target):
    source, = [arg.split(":")[0] for arg in args if arg.endswith(":" + target)]
    return Path(source)
work = mount("/sandbox")
sessions = mount("/home/node/.codex/sessions")
assert sessions == work / ".agent_sessions/codex"
assert f"{work}/.git:/sandbox/.git:ro" in args
assert not (work / ".claude").exists()
home = work / ".agent_sessions/fake-home"
home.mkdir(exist_ok=True)
if not (home / "sessions").is_symlink():
    (home / "sessions").symlink_to(sessions)
os.environ.update(CODEX_HOME=str(home), FAKE_DOCKER="1")
os.chdir(work)
os.execv(sys.executable, [sys.executable, "fake-codex", *args[args.index("/sandbox/fake-codex")+1:]])
"""


@pytest.fixture(autouse=True)
def fake_cli(tmp_path, monkeypatch):
    """Never load host authentication or start the real Codex CLI."""
    monkeypatch.setenv("CODEX_API_KEY", "fake-test-key")
    if not os.environ.get("PRPL_AGENT_TEST_IMAGE"):
        exe = tmp_path / "docker"
        exe.write_text(f"#!{sys.executable}\n" + _FAKE_DOCKER)
        exe.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    original_cli = CodexBackend.build_cli_cmd

    def command(self, config):
        args = original_cli(self, config)
        return ["python3", "/sandbox/fake-codex", *args[1:]]

    monkeypatch.setattr(CodexBackend, "build_cli_cmd", command)
    containers = []
    original = codex_runner.build_docker_run_cmd

    def record_container(*args, **kwargs):
        cmd = original(*args, **kwargs)
        containers.append(cmd[cmd.index("--name") + 1])
        return cmd

    monkeypatch.setattr(codex_runner, "build_docker_run_cmd", record_container)
    yield
    if not os.environ.get("PRPL_AGENT_TEST_IMAGE"):
        return
    for name in containers:
        result = subprocess.run(
            ["docker", "inspect", name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0:
            subprocess.run(["docker", "rm", "-f", name], check=False, timeout=10)
            pytest.fail(f"Production runner failed to remove container {name}")
        assert "no such" in result.stderr.lower(), result.stderr


def prepare(directory, steps):
    """Install the deterministic CLI and its script in an isolated workspace."""
    directory.mkdir(parents=True)
    plan = directory / "plan.json"
    plan.write_text(json.dumps(steps))
    sandbox = directory / "sandbox"
    setup_sandbox_dir(
        sandbox,
        {
            "fake_plan.json": plan,
            "fake-codex": Path(__file__).parent / "fixtures/fake_codex_cli.py",
        },
        claude_hooks=False,
    )
    return sandbox


def run_plan(directory, steps, budget=5):
    """Run the production parser and retry loop against a fake CLI."""
    config = SandboxConfig(
        sandbox_dir=prepare(directory, steps),
        docker_image=os.environ.get("PRPL_AGENT_TEST_IMAGE", DEFAULT_DOCKER_IMAGE),
        output_filename="approach.py",
        prompt="Improve the saved policy.",
        strict_firewall=True,
        max_budget_usd=budget,
    )
    backend = CodexBackend(pricing=CodexPricing(input=4, cached_input=0.4, output=20))
    result = run_with_rate_limit_retry(config, backend)
    trace = [
        json.loads(line)
        for line in (config.sandbox_dir / "trace.jsonl").read_text().splitlines()
    ]
    return result, trace, config.sandbox_dir


def test_unchanged_policy_validation_can_continue(tmp_path):
    """Useful validation need not change policy or finish within two retries."""
    result, trace, sandbox = run_plan(
        tmp_path / "loop",
        [
            {"cost": 3.2, "policy": POLICY},
            {"cost": 0.1, "validate": True, "assert_finishing_contract": True},
            {"cost": 0.1, "validate": True, "assert_finishing_contract": True},
            {"cost": 0.1, "validate": True, "confident": True},
        ],
    )
    assert len(trace) == 4
    assert [t["resume"] for t in trace] == [False, True, True, True]
    assert [t["status"]["remaining_usd"] for t in trace] == pytest.approx(
        [5, 1.8, 1.7, 1.6]
    )
    assert result.total_cost_usd == pytest.approx(3.5)
    assert result.generation_metrics.stop_reason is None
    assert result.generation_metrics.unconfirmed_solution_retries == 3
    assert (sandbox / "validation.txt").read_text().splitlines() == ["passed"] * 3
    assert result.success
    assert runpy.run_path(str(result.output_file))["score"]() == 1


def test_warning_allows_targeted_work_then_confident_exit(tmp_path):
    """A resumed finishing pass can change the policy and genuinely confirm."""
    result, trace, _ = run_plan(
        tmp_path / "finish",
        [
            {"cost": 3.2, "policy": POLICY, "assert_finishing_contract": True},
            {
                "cost": 0.1,
                "policy": POLICY.replace("1", "2"),
                "assert_finishing_contract": True,
            },
            {"cost": 0.1, "confident": True, "assert_finishing_contract": True},
        ],
    )
    assert len(trace) == 3
    assert result.total_cost_usd == pytest.approx(3.4)
    assert result.generation_metrics.stop_reason is None
    assert runpy.run_path(str(result.output_file))["score"]() == 2


def test_low_confidence_iterations_continue_with_budget(tmp_path):
    """Resume low-confidence exits without an artificial iteration cap."""
    result, trace, _ = run_plan(
        tmp_path / "progress",
        [
            {"cost": 1, "policy": POLICY},
            {"cost": 0.1},
            {"cost": 0.1, "policy": POLICY.replace("1", "3")},
            {"cost": 0.1},
            {"cost": 0.1, "confident": True},
        ],
    )
    assert len(trace) == 5
    assert result.total_cost_usd == pytest.approx(1.4)
    assert result.generation_metrics.stop_reason is None


def test_tiny_remainder_stops_resuming(tmp_path):
    """Do not start another invocation with only fifty cents remaining."""
    result, trace, _ = run_plan(
        tmp_path / "tiny",
        [
            {"cost": 4.2, "policy": POLICY},
            {"cost": 0.2},
            {"cost": 0.1},
        ],
    )
    assert len(trace) == 3
    assert result.total_cost_usd == pytest.approx(4.5)
    assert result.generation_metrics.stop_reason == "error_max_budget_usd"


def test_real_process_hard_cutoff_includes_subagent_and_saved_code(tmp_path):
    """Kill while the CLI and setsid child are active, then load saved code."""
    result, trace, sandbox = run_plan(
        tmp_path / "kill",
        [
            {
                "cost": 3,
                "child_cost": 2,
                "policy": POLICY,
                "child": True,
                "wait_for_kill": True,
            },
        ],
    )
    assert len(trace) == 1
    assert result.total_cost_usd == pytest.approx(5)
    assert result.generation_metrics.stop_reason == "error_max_budget_usd"
    assert not (sandbox / "survived_cutoff").exists()
    assert runpy.run_path(str(result.output_file))["score"]() == 1


@pytest.mark.parametrize(
    "fault",
    ["delete_ledger", "malformed_ledger", "model_change", "status_write_failure"],
)
def test_mid_run_accounting_fault_kills_without_retry(tmp_path, fault):
    """A live monitoring failure cannot leave the model running unmetered."""
    result, trace, sandbox = run_plan(
        tmp_path / fault,
        [
            {"cost": 0.1, "policy": POLICY, "fault": fault},
        ],
    )
    assert len(trace) == 1
    assert result.total_cost_usd is None
    assert result.generation_metrics.stop_reason == "error_budget_accounting"
    assert not (sandbox / "survived_cutoff").exists()


def test_parallel_cutoff_and_success_are_isolated(tmp_path):
    """Stopping one experiment must not stop or contaminate its neighbor."""
    plans = [
        [
            {"cost": 3.2, "policy": POLICY},
            {"cost": 0.8},
            {"cost": 1, "wait_for_kill": True},
        ],
        [{"cost": 0.5, "policy": POLICY, "confident": True}],
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(run_plan, tmp_path / str(i), plan)
            for i, plan in enumerate(plans)
        ]
        results = [f.result(timeout=120) for f in futures]
    assert results[0][0].generation_metrics.stop_reason == "error_max_budget_usd"
    assert results[0][0].total_cost_usd == pytest.approx(5)
    assert results[1][0].generation_metrics.stop_reason is None
    assert results[1][0].total_cost_usd == 0.5
    assert len(results[1][1]) == 1


def test_rate_limit_continuation(tmp_path, monkeypatch):
    """Recover from a reported quota reset without restarting or recharging."""
    waits = []
    monkeypatch.setattr(rate_limit, "wait_for_rate_limit_reset", waits.append)
    result, trace, _ = run_plan(
        tmp_path / "limited",
        [
            {"cost": 1, "policy": POLICY, "error": "Usage limit resets 3am UTC"},
            {"cost": 1, "confident": True},
        ],
    )
    assert result.success
    assert waits == ["3am UTC"]
    assert trace[1]["resume"] and trace[1]["status"]["remaining_usd"] == 4
    assert result.generation_metrics.rate_limit_retries == 1


def test_agent_follow_up_and_reset(tmp_path):
    """Each explicit user prompt gets a fresh allowance and confidence check."""
    work = prepare(
        tmp_path / "agent",
        [
            {"cost": 1, "confident": True},
            {"cost": 1, "confident": True},
            {"cost": 1, "confident": True},
        ],
    )
    agent = CodexAgent(
        work,
        strict_firewall=True,
        docker_image=os.environ.get("PRPL_AGENT_TEST_IMAGE", DEFAULT_DOCKER_IMAGE),
    )
    (work / "AGENTS.md").write_text("Workspace instructions")
    for prompt in ("first", "second", "fresh"):
        if prompt == "fresh":
            agent.reset()
        reply = agent.query(prompt)
        assert reply.metadata["total_cost_usd"] == pytest.approx(2.5)
        assert reply.metadata["budget_spent_usd"] == pytest.approx(2.5)
        assert reply.metadata["model_usage"]["gpt-6-astra"]["output_tokens"] == 50_000
        assert (work / "AGENTS.md").read_text() == "Workspace instructions"
    trace = [json.loads(x) for x in (work / "trace.jsonl").read_text().splitlines()]
    assert [x["resume"] for x in trace] == [False, True, False]
    assert all(x["status"]["max_budget_usd"] == 5 for x in trace)
    assert all(not x["confident_at_start"] for x in trace)
    assert 'model_reasoning_effort="high"' in trace[0]["args"]
    assert trace[1]["args"][:4] == ["exec", "resume", "--last", "--all"]
    agent.reset()
    assert not (work / ".agent_sessions/codex").exists()


def test_api_key_only(monkeypatch):
    """Pass only the environment variable name on the Docker command line."""
    monkeypatch.setenv("CODEX_API_KEY", "fake")
    with codex_runner.docker_codex_auth() as args:
        assert args == ["-e", "CODEX_API_KEY"]


def test_timeout_preserves_workspace(tmp_path):
    """A silent CLI cannot keep running past the configured timeout."""
    work = prepare(tmp_path / "timeout", [{"cost": 0.5, "wait_for_kill": True}])
    agent = CodexAgent(
        work,
        timeout=1.0,
        strict_firewall=True,
        docker_image=os.environ.get("PRPL_AGENT_TEST_IMAGE", DEFAULT_DOCKER_IMAGE),
    )
    with pytest.raises(TimeoutError):
        agent.query("wait")
    assert not (work / "survived_cutoff").exists()
    assert not (work / "AGENTS.md").exists()


def test_budget_includes_interrupted_attempts(tmp_path, monkeypatch):
    """A rate-limit wait and an early return both consume the same allowance."""
    monkeypatch.setattr(rate_limit, "wait_for_rate_limit_reset", lambda _: None)
    work = prepare(
        tmp_path / "budget",
        [
            {"cost": 0.5, "error": "Usage limit resets 3am UTC"},
            {"cost": 0.5},
            {"cost": 0.5, "confident": True},
        ],
    )
    agent = CodexAgent(
        work,
        strict_firewall=True,
        docker_image=os.environ.get("PRPL_AGENT_TEST_IMAGE", DEFAULT_DOCKER_IMAGE),
    )
    meta = agent.query("work").metadata
    assert meta["rate_limit_retries"] == meta["unconfirmed_solution_retries"] == 1
    assert meta["budget_spent_usd"] == pytest.approx(3.75)
    assert meta["total_cost_usd"] == pytest.approx(2.50)
    assert meta["aborted_cost_usd"] == pytest.approx(2.50)
