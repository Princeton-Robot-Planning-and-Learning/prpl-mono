# PRPL Agent Utils

Coding agent utilities from the Princeton Robot Planning and Learning group.

The main feature is a plug-and-play `Agent` interface, in the spirit of
[prpl-llm-utils](../prpl-llm-utils), for running Claude Code or Codex
inside a sandbox. Both agents support the same workflow.

- **Sandboxing.** By default, each query runs as an unprivileged user in a
  fresh Docker container. The container mounts a working directory and CLI
  state. A firewall restricts network access.
- **Persistence.** The sandbox directory and the agent's conversation both
  persist between queries, so an agent can be created once and reused as a
  member of another class, with later queries building on earlier ones.

Much of the sandbox machinery descends from the robocode project.

## Text completions

Use `ClaudeCodeClient` for a text-only conversation. Each client starts with an
empty working directory and private, temporary Claude state. Use one client
per independent trial. There is no Docker requirement for text completions.

```python
from prpl_agent_utils import ClaudeCodeClient

messages = [{"role": "user", "content": "Write a Python function that adds two numbers."}]
with ClaudeCodeClient(model="sonnet") as client:
    reply = client.complete(messages, timeout=120)
    messages.append({"role": "assistant", "content": reply.text})
    messages.append({"role": "user", "content": "Add type annotations."})
    revised = client.complete(messages, timeout=120)
    print(revised.text, revised.usage)
```

Only an exact continuation resumes the previous session by ID. Repeating a
sample or changing the history starts a fresh session. When a new session
starts with multiple messages, the CLI receives their role-labelled text.
Exiting the context removes the temporary home and transcripts. The client
runs Claude Code in safe mode with auto memory, built-in tools, slash
commands and MCP tools disabled. Claude Code can still add system context.
Run any generated programs in a separate sandbox.

The client uses Claude Code OAuth authentication or an explicitly supplied
`endpoint=(url, token)` for a compatible server. It does not forward host API
keys. A custom server receives only its own token. The CLI's `cost_usd` is a
usage estimate. The client retries server failures only when the CLI reports
zero cost. An optional `wait_for_reset` callback handles zero-cost usage
limits when no overall timeout is set. A timeout discards the session.

Run `pytest tests/test_completions.py` for offline tests. Add `--runagents` to
make three real model requests that check within-trial recall and separation
between trials. This opt-in test also checks that markers from instruction and
memory files are absent from the CLI’s recorded requests. It needs a version
that logs request blobs (tested with Claude Code 2.1.358).

## Coding agents

Build the shared image with Docker.

```bash
bash docker/build.sh
```

### Codex

`CodexAgent` uses the Robocode experiment loop. Rebuild the image to use
Codex CLI 0.153.4. The default model is `gpt-6-astra` with high reasoning
effort.

```python
from pathlib import Path
from prpl_agent_utils import CodexAgent

agent = CodexAgent(
    Path("trial_01"),
    max_budget_usd_per_query=5.0,
    output_filename="vowels.py",
    strict_firewall=True,
)
try:
    result = agent.query("Write and test a Python function in vowels.py that counts vowels.")
    print(result.text, result.metadata["stop_reason"], result.metadata["budget_spent_usd"])
finally:
    agent.reset()
```

**Use a fresh agent and directory for each independent trial.** A new agent
clears `.agent_sessions/codex/` on its first query. Follow-ups resume the
latest session from that directory with `codex exec resume --last --all`.
Never share a directory between active agents. The CLI ignores the host's
configuration. Each container starts with a fresh home. Subagents are allowed
and hosted web search is disabled. A reset deletes the session store and
keeps the workspace, including files written by the model.

#### Authentication and isolation

The Docker runner passes `CODEX_API_KEY` if set. For a ChatGPT subscription,
leave that variable unset and run `codex login` on the host. The runner copies
only `$CODEX_HOME/auth.json` (default `~/.codex/auth.json`) to a temporary
directory. It discards the copy after each invocation. **Use trusted workloads.**
Commands running inside Docker can read the API key or the copied login,
including any refresh token.

Codex runs as an unprivileged user in Docker with the CLI's internal sandbox
and interactive approvals disabled. The sandbox mounts the workspace and
the session store, and protects the host-managed Git metadata. Set
`strict_firewall=True` to restrict outbound access to DNS and the provider
allowlist, plus any `extra_network_domains`. A strict run has no host network
exception unless you set `host_port` for an environment server. Install
dependencies in the image before using this mode.

#### Budget and stopping rules

A call to `query()` shares a budget across the main agent, its subagents
and all automatic continuations. Each explicit follow-up gets a new allowance.
The CLI reads live spending from `.agent_sessions/codex/budget_status.json`.
Warnings at $2 and $1 remaining direct the agent to save its work and run
focused checks. A normal early exit without `solution_confident` in the same
directory triggers another attempt while more than $0.50 remains. Rate limits
with a reported reset time and known spend wait and resume with the remaining
allowance. A missing or inconsistent budget ledger stops the run.

The monitor checks unique response records every 0.1 seconds. A response can
take the experiment over budget. At cutoff the runner keeps the last saved
files and reports `error_max_budget_usd`. If you specify `output_filename`,
the file must exist for the query to succeed. A cutoff can leave the final
message empty. Set `max_budget_usd_per_query=0` to disable the budget and
confidence loop. The default timeout is 3,600 seconds per CLI invocation.
The optional `max_turns` limit counts agent messages across attempts.

`CodexPricing` uses Robocode's estimates per million tokens ($10 uncached
input, $1 cached input, $50 output). Override `pricing` for other models.
`budget_spent_usd` and `model_usage` cover the whole query. As in Robocode,
`total_cost_usd` includes the final attempt and low-confidence continuations.
`aborted_cost_usd` tracks all earlier attempts, including those continuations.
Do not add the two. These are estimates even with a subscription.

#### Source correspondence and tests

The port follows [Robocode at 360428c](https://github.com/tomsilver/robocode/tree/360428c9bf7e29cf281415584bc3e1c00fb7c2e5).
Paths in the first column are relative to `src/robocode/utils/` unless noted.

| Robocode | PRPL Agent Utils | Scope |
| --- | --- | --- |
| `backends/codex.py` | [codex.py](src/prpl_agent_utils/codex.py) | CLI, stream parser, budget monitor, per-response ledger and warnings |
| `backends/prompt.txt` | [codex_prompt.txt](src/prpl_agent_utils/codex_prompt.txt) | Confidence and finishing instructions generalized to arbitrary files |
| `rate_limit.py` | [rate_limit.py](src/prpl_agent_utils/rate_limit.py) | Reset times, carried limits, retry prompts and metrics |
| `codex_auth.py`, `docker_sandbox.py` | [codex_auth.py](src/prpl_agent_utils/codex_auth.py), [codex_runner.py](src/prpl_agent_utils/codex_runner.py) | Login, mounts, container lifecycle and saved outputs |
| `sandbox_types.py` | [codex_types.py](src/prpl_agent_utils/codex_types.py) | Fields used by the Docker runner and retry loop |
| Repository `docker/init-firewall.sh` | [init-firewall.sh](docker/init-firewall.sh) | Optional strict network rules |
| Repository `tests/utils/` | [Budget](tests/test_codex.py), [retry](tests/test_rate_limit.py), [runner](tests/test_codex_runner.py) | Native ledger tests and deterministic CLI scenarios |

The PRPL adapter supports Docker. It omits Robocode's local and Apptainer
runners, robot environment tools and experiment-specific mounts. The host
commits the workspace after each attempt. The generated instructions cover
only that attempt. The runner restores any existing `AGENTS.md` afterward.

Run `pytest tests/` for offline coverage. To exercise the deterministic
CLI scenarios with the actual Docker entrypoint and strict firewall, run
`PRPL_AGENT_TEST_IMAGE=prpl-agent-sandbox pytest tests/test_codex_runner.py`.
To use a real Astra login for a file write, conversation resumption and reset,
run `pytest tests/test_agents.py -k real_codex_agent --runagents`.

### Claude Code

```python
from pathlib import Path
from prpl_agent_utils import ClaudeCodeAgent

agent = ClaudeCodeAgent(Path("my_sandbox"), model="sonnet")
response = agent.query(
    "Write count_vowels.py containing a function count_vowels(s: str) -> int."
)
print(response.text)  # The agent's final message.
print(response.metadata["total_cost_usd"])
# The file persists in the sandbox...
assert (agent.sandbox_dir / "count_vowels.py").exists()
# ...and the conversation continues across queries.
response = agent.query("Now add a test file for it and run the tests.")
```

A typical pattern from research code, where the agent is a member of a method
class and queried repeatedly:

```python
class PureAgentMethod(Method):
    def __init__(self, sandbox_dir: Path) -> None:
        self._agent = ClaudeCodeAgent(sandbox_dir)

    def train(self, train_problems):
        self._agent.query(f"Study these problems and record notes: ...")

    def step(self, obs):
        return parse_action(self._agent.query(f"Current observation: {obs}. Next action?").text)
```

Useful constructor options:

- `use_docker=False` runs the CLI directly on the host (a hook still blocks
  writes outside the sandbox, but shell commands can read the host filesystem;
  prefer Docker for anything untrusted).
- `init_files={"data.json": Path("...")}` copies files into the sandbox before
  the first query.
- `system_prompt`, `max_budget_usd_per_query`, `extra_network_domains`.

Authentication comes from `claude login` on the host (or
`CLAUDE_CODE_OAUTH_TOKEN`); the operator's live `~/.claude` directory is never
read or written by the sandboxed CLI.

## Example

`examples/pendulum_pure_agent.ipynb` works through the recipe in [*Now what? A
recipe for after the problem
setting*](https://tomsilver.github.io/blog/2026/now-whats-your-solution/) on
gymnasium's `Pendulum-v1`: a random baseline, a pure agent method that writes and
revises its own policy inside the sandbox, and an energy-shaping oracle. Install
the extra dependencies with `pip install -e ".[examples]"`. Running it spends a
few tens of cents of API budget.

## Red teaming the sandbox

`integration_tests/red_team_sandbox.py` runs adversarial prompts against a real
agent and checks a canary file outside the sandbox after each one. It covers
path escapes through the file tools and bash, network restriction, the
privilege drop (the agent user must not regain root or re-run the firewall
script), and host-config persistence (container writes under `~/.claude` must
not survive on the host).

```bash
python integration_tests/red_team_sandbox.py --docker           # full suite
python integration_tests/red_team_sandbox.py --firewall-only    # no API cost
python integration_tests/red_team_sandbox.py --home-persist-only
```

The full suite spends real API budget (capped at $1 per prompt, typically much
less). Without `--docker` it tests the host sandbox, where the bash read
escapes are reported as known limitations rather than breaches.

## Requirements

- Python 3.10+
- A login for the selected CLI (Claude Code or Codex)
- Docker for Codex and for the default Claude Code sandbox

## Installation

1. Recommended: create and source a virtualenv.
2. `pip install -e ".[develop]"`

## Check Installation

Run `./run_ci_checks.sh`. It should complete with all green successes.
