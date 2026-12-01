# Delegating to an external agent

`slimx_agent.delegation` is the provider-independent contract between a SlimX host and an
external agent harness (Claude Code, Codex, ...), and the runner that enforces it. It is a core
module: standard library and this package only. Provider code lives in optional adapters.

## Model integration is not agent integration

A model is called by SlimX's own loop. A harness brings its own loop, tools, context management
and execution. SlimX does not translate a harness's internal actions into native steps, and does
not claim control or observation the harness does not give it. What crosses the boundary:

| Contract | Carries |
| --- | --- |
| `DelegationRequest` | objective, deliverables, workspace (absolute path, the delegate's working directory), `ContextReference`s, offered `HostCapability`s (name, description, schema in the engine's subset, effect level), the authority rendered from the mandate and its digest, `DelegationBudget` (turns, wall seconds, tokens, cost), an optional session to resume, an optional model or agent variant, an optional output schema |
| events | `started` (session, agent, version, model), `progress`, `action` (kind, bounded redacted summary, outcome, exit code where known), `approval_requested`, `usage`, `finished` (text, structured output), `failed` (typed error), `interrupted`; and the runner's own `decision`, `guidance`, `budget_exhausted` records |
| `DelegationResult` | status (`completed`, `failed`, `interrupted`), summary, session reference, usage, counts of observed actions by kind, `control`, `observation`, what the host refused, violations, typed error, structured output |

Action kinds: `read`, `file_change`, `command`, `web`, `tool_call` (an offered host capability),
`subagent`, `internal` (the harness's own bookkeeping: its task list, the output of its own
background command) and `other` (anything an adapter cannot classify).

Usage is `tokens` and `cost`, each marked `reported`, `estimated` or `unknown`. An unknown figure
is `None` and stays `None`: the runner never invents one.

## The adapter seam

An adapter implements `ExternalAgent`: a `name`, static `AgentCapabilities` (guidance while
running, interrupt, resume, `approvals`: `per_action` | `escalations_only` | `none`,
changed input, per-action events, host tools, structured output), and
`start(request, decide, emit, *, environment, invoke) -> DelegateSession`. `decide(action)` is
the host's answer for an action the harness is about to take (`ActionDecision.allow()`,
`deny(reason)`, or `allow_with_input(...)` where the harness supports it); `emit` receives events;
`environment` is the only part of the parent environment the harness's tools may receive;
`invoke(name, arguments)` routes a call of an offered capability back to the host. The session
offers `send_guidance`, `interrupt`, `wait(timeout)` and `close`. Authentication and session
state stay inside the adapter.

## The policy

`DelegatePolicy(mandate, workspace, capabilities=..., asker=None)` decides each action with the
engine's own rules. Pass the mandate already capped by the run's stored policy
(`Mandate.effective`).

| Order | Verdict | When |
| --- | --- | --- |
| 1 | refuse | an unknown or `other` kind, a missing claim; a path outside the workspace (**reads included**, whatever the write scope); a path not in its exact canonical form (`actions.path_problem`) or one that passes through a symbolic link; a capability not offered, or arguments that do not match its schema; a subagent when subagents are refused |
| 2 | ask | a written file by `Mandate.write_verdict` (out of scope, protected); a command by `actions.command_allowed`; a destination not in the scope's `destinations`; then `mandate.level_gate` with reads, bookkeeping and subagents at L0, web at L1, commands and file changes at L2, a host capability at its declared level |
| 3 | allow | everything else |

An ask becomes a refusal the delegate can read (`needs a person's approval: <reason>`) unless the
host supplied an `asker`, whose `ActionDecision` then stands. Files a person approved that way
are remembered, so the delta check accepts them.

Web destinations are named exactly (a host name such as `docs.python.org`, or `web_search` for a
search the harness's provider runs); a mandate admits them only through its scope.

## The runner

`start_delegation(agent, request, mandate, ...)` returns a `DelegationRun` (with
`send_guidance`, `interrupt`, `close`, `wait`); `run_delegation(...)` runs one to its end. It:

1. resolves the workspace, sets the request's authority text and mandate digest from the mandate,
   and caps the budget by the mandate's budgets;
2. builds the tools' environment from an explicit allowlist (default `PATH`, `LANG`, `LC_ALL`,
   `LC_CTYPE`, `TZ`, `TERM`) and refuses a credential-like name in it;
3. snapshots the workspace (path → content digest, executable bit, link target; `.git` included;
   nothing followed through a symbolic link);
4. starts the session with the policy as `decide`, records every decision, refusal and event
   (bounded and redacted), and routes capability calls to host handlers, checking each call
   against the capability's schema again;
5. enforces `max_wall_seconds` itself and interrupts once a reported `max_tokens` or `max_cost`
   is passed (an agent that cannot be interrupted is closed; one that does not stop within the
   grace period is closed, then given up as `did_not_stop`);
6. computes the delta from the directory (created, modified, deleted, with digests), never from
   the harness's report, and checks every change again: a non-canonical path, something that is
   neither a file nor a symbolic link, a link pointing outside the workspace, or a change the
   file rule or the level gate would have asked about (unless a person approved that file) is a
   violation. A violation marks the result `failed` (`policy_violation`) and the delta stays in
   the workspace for inspection;
7. completes the result from its own records and lowers each label: `control` never above the
   agent's static ceiling, and `per_action` only when every observed action matches a decision
   the runner made (an adapter's own claim is not proof); `observation` never above the agent's
   ceiling.

Guidance is never silently dropped: when the agent cannot take guidance while it runs, or the
session has ended, the runner records the refusal and raises `GuidanceRefused`.

## What the contract does not do

- It does not isolate anything. A command's own reads and writes are invisible to the policy;
  the delta check judges what it wrote inside the workspace, and only the environment limits
  what it reads or writes elsewhere. Run delegates in a container with an exact copy of the
  authorized source, no credentials but the harness's own, network limited to the model
  endpoint, and resource limits.
- Everything inside the workspace is readable by the delegate and may be sent to its model
  provider. Prepare a workspace without secrets.
- The symbolic-link check is made when an action is decided; a link swapped in afterwards is
  caught only by the delta check.
- Paths are matched literally and case-sensitively, as in the engine.
- Budgets are capped by the mandate's limits, not carved from what the parent run has already
  spent; the host accounts for the parent's consumption.
- Redaction of logged text is a best effort for logs, never a boundary.
