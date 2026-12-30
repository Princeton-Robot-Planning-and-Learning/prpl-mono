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

Build the shared image with Docker. Rebuild it if your image predates Codex support.

```bash
bash docker/build.sh
```

### Codex

Run `codex login` with ChatGPT on the host. The agent reads a file-backed login
from `$CODEX_HOME/auth.json` (default `~/.codex/auth.json`). It never falls back to
API keys. Renew an expired login on the host.

```python
from pathlib import Path
from prpl_agent_utils import CodexAgent

agent = CodexAgent(Path("trial_01"), model="gpt-6-astra", reasoning_effort="medium")
try:
    reply = agent.query("Write a Python function in vowels.py that counts vowels.")
    print(reply.text, reply.metadata["total_cost_usd"])
    agent.query("Write a test and run it.")
finally:
    agent.reset()
```

Each instance resumes only its own thread. `reset()` deletes the conversation
and keeps the workspace files. For independent trials, create a new agent and
use a fresh directory for each one. The agent disables CLI memory, plugins,
subagents and web search. It does not load your Codex configuration or sessions.
Use `system_prompt` for developer instructions and `init_files` to seed the workspace.

Codex runs only inside Docker. The container provides isolation, so the CLI's
internal sandbox and interactive approvals are disabled. Use a trusted image
and trusted workloads. Code in the container can read a temporary copy of the
ChatGPT access token. The refresh token stays on the host.

The image pins Codex CLI 0.180.0. The agent estimates each query's cost from
unique response records in the CLI session log. The default `CodexPricing`
uses Robocode's Astra rates of $10 per million uncached input tokens, $1 per
million cached input tokens and $50 per million output tokens. Override
`pricing` for other models. These estimates measure usage on a subscription.

The default `max_budget_usd_per_query` is $5. Set it to zero to disable the
limit. The agent checks usage after model responses, so a query can exceed
its budget. A budget stop returns `stop_reason="budget"` in the metadata.
A timeout (default 3,600 seconds) raises `TimeoutError`. Both discard the
conversation and preserve files.

Run `pytest tests/test_codex.py` for offline tests. To check file writes,
conversation resumption and reset with three real Astra queries, run
`pytest tests/test_agents.py -k real_codex_agent --runagents`.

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
