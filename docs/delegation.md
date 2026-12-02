# Delegating to an external agent

`slimx_agent.delegation` is the provider-independent contract between a SlimX host and an
external agent harness (Claude Code, Codex, ...), and the runner that enforces it. It is a core
module: standard library and this package only, and it starts nothing. Provider code lives in
optional adapters.

**Run a delegate only in an environment you are willing to give that agent.** The runner and the
adapter decide what they can (each tool call where the harness asks, the workspace delta, the
budgets) and say what they could not (`control`, `observation`, `unenforced_budgets`). Everything
else the harness does is bounded only by its environment: the files, network, credentials and
processes its user can reach. `examples/delegate_claude_code.py` and its live probe are meant for
a disposable container.

## Model integration is not agent integration

A model is called by SlimX's own loop. A harness brings its own loop, tools, context management
and execution. SlimX does not translate a harness's internal actions into native steps, and does
not claim control or observation the harness does not give it. What crosses the boundary:

| Contract | Carries |
| --- | --- |
| `DelegationRequest` | objective, deliverables, workspace (absolute path, the delegate's working directory), `ContextReference`s, offered `HostCapability`s (name, description, schema in the engine's subset, effect level), the authority rendered from the mandate and its digest, `DelegationBudget` (turns, wall seconds, tokens, cost, actions), an optional `resume` (the `resume_token` of an earlier result), an optional `workspace_identity` (the host's name for this prepared workspace; ControlRoom passes the source snapshot's digest), an optional model or agent variant, an optional output schema |
| events | `started` (session, agent, version, model), `progress`, `action` (kind, bounded redacted summary, outcome, exit code where known), `approval_requested`, `usage`, `finished` (text, structured output), `failed` (typed error), `interrupted`; and the runner's own `decision`, `guidance`, `budget_exhausted` records |
| `DelegationResult` | status (`completed`, `failed`, `interrupted`), summary, session reference, `resume_token` (what a later request passes as `resume`; the host keeps it with the workspace it belongs to) or `resume_unavailable` (why there is none when the agent could otherwise resume), usage, counts of observed actions by kind, `control`, `observation`, what the host refused, violations, typed error, structured output, what it consumed (`Consumption`), `over_budget` (each limit it went past) and `unenforced_budgets` |

Action kinds: `read`, `file_change`, `command`, `web`, `tool_call` (an offered host capability),
`subagent`, `internal` (the harness's own bookkeeping: its task list, the output of its own
background command) and `other` (anything an adapter cannot classify).

Usage is `tokens` and `cost`, each marked `reported`, `estimated`, `lower_bound` or `unknown`. An
unknown figure is `None` and stays `None`: the runner never invents one. A `lower_bound` is what
was counted before a session ended without a final figure (closed mid-turn, or given up as
`did_not_stop`): the cut-off turn's usage is missing, so the real figure is at least this.

These are the delegation's own types, beside the engine's. `DelegateUsage` is neither
`model.ModelUsage` (one model call's tokens and cost) nor `objective.Usage` (the run's cumulative
usage the host measured): it is one session's total with a basis per figure, which neither can
express; it is validated by the same `objective.usage_problem`. `RemainingBudget` and
`Consumption` have no engine counterpart; a host that runs a delegation inside an objective run
converts at that seam. The delegation's events (`budget_exhausted` among them) are the runner's
log of one session, not run-journal events: a host that journals a delegation maps them, and a
member's change to the run's budgets stays the engine's `agent.budget.revised`.

## The adapter seam

An adapter implements `ExternalAgent`: a `name`, static `AgentCapabilities` (guidance while
running, interrupt, resume, `approvals`: `per_action` | `escalations_only` | `none`,
changed input, per-action events, host tools, structured output, `model_endpoints`), and
`start(request, decide, emit, *, environment, invoke) -> DelegateSession`. `decide(action)` is
the host's answer for an action the harness is about to take (`ActionDecision.allow()`,
`deny(reason)`, or `allow_with_input(...)` where the harness supports it); `emit` receives events;
`environment` is the only part of the parent environment the harness's tools may receive;
`invoke(name, arguments)` routes a call of an offered capability back to the host. The session
offers `send_guidance`, `interrupt`, `wait(timeout)` and `close`. Authentication and session
state stay inside the adapter.

The runner does not trust an adapter to order its calls; these rules are the runner's, not the
adapter's:

- Once the session is stopped, nothing more is allowed: after the runner's budget stop, a token,
  cost or action count reported past its limit, the wall clock past `max_wall_seconds`, or the
  session's own terminal event (`finished`, `failed`, `interrupted`), every further decision is
  refused as `delegation_stopped`, and so is every host capability call.
- `invoke` runs a host capability only for a call the runner itself decided as allowed: the
  same capability with the same arguments (the changed input, when the host changed it), each
  approval once. The seam carries no action id (an SDK's in-process tool handler is given only
  the arguments), so the approval is matched by capability and arguments. A call without one is
  refused (`adapter_contract`), recorded in `refused`, and the result claims no `per_action`
  control.
- Settlement closes admission and waits for every already admitted host handler before final
  workspace inspection. A handler's completion counts as work even if the adapter returned its
  result earlier. The host must give handlers their own cancellation and deadlines: the runner
  cannot terminate arbitrary Python callbacks, and settlement waits if one does not return.
  Calling `wait()` from a handler itself raises `DelegationError`; event callbacks produced on
  that handler's thread are deferred until the handler returns. A synchronous event callback
  cannot call `wait()` before settlement either (`DelegationError`), because the adapter may
  still be waiting for that callback's stack to return. It can read an already settled outcome.
- Arguments and claims are compared by a digest of a canonical form. It equates only what a JSON
  round trip may change: the order of keys, an integer key and its text (JSON keys are
  strings), a list and a tuple, and an integral float and its integer (`1.0` and `1`; a
  JavaScript harness writes `1.0` as `1`). It does not equate `true` and `1`, a string and a
  number (`"1"` and `1`), `null` and a missing key, or a non-integral float and anything else.
  A value that is not plain JSON (a `Decimal`, bytes, a path, a set, a non-finite number, a key
  that is neither a string nor an integer, two keys with the same text) matches nothing: an
  action claiming one is refused (`invalid_arguments`), and a host capability called with one
  does not run (`adapter_contract`).
- What the adapter or the host's asker hands the runner is copied once, where it crosses, and
  never read through their reference again: a host capability's arguments before anything is
  checked (the schema check, the approval's digest and the handler all get that one copy), an
  ask before it is judged (the policy and the asker get a copy of their own), a changed input
  as the decision is committed (the adapter is handed the copy that was digested), every event
  as it is recorded (text and numbers as built-in types, a usage made again, a structured
  output copied), and the result's usage, error and structured output. An adapter that changes
  a mapping or list it passed, from any thread, changes nothing the runner checked, ran or
  recorded. A structured output that is not plain JSON is dropped (`adapter_contract`). The
  adapter is handed copies of the host capabilities' schemas and of `output_schema`, which must
  be plain JSON, so changing them changes no check.
  Each copy allows at most 100 levels, one million visited parts (keys included), and 4096 bits
  per integer. Shared nested values count on every visit; all of an action's claims share one
  budget. Text fields containing other values become `[not text]` and a contract breach instead
  of invoking adapter-owned formatting. Exceptions retain only their class name and text
  arguments, bounded and redacted. These are value-copy bounds, not a sandbox for adapter code.
- An action id names what was approved under it (kind, tool and a digest of every claim). The
  same action asked about again before it ran (a hook and a permission callback, say) is one
  action, and so is the confirmation of an input the host changed; anything else under that id,
  or the same action again after it ran, is a new action, judged and counted on its own.
- An `action` event is decided only when it matches an approval the runner made under its id,
  with the same kind and tool, and each approval covers one event; the event's own `decided`
  flag is not proof. Any other event withdraws `per_action` control.
- `decision` and `budget_exhausted` records are the runner's own: from the adapter they are
  dropped, recorded as `adapter_contract`, and the result claims no `per_action` control.
- Asks may come at the same time, from several threads. Each decision is committed under one
  lock with everything it depends on, checked again there: the stop, the action budget, the
  approvals by id and the host capability approvals (the host's own decision, which may wait on
  a person, runs outside it). Two asks at once cannot both take the last action, one action
  asked about twice at once counts once, and a person's approval of a file counts for the delta
  check only when its decision is committed as allowed.
- The host's `on_event` gets every recorded event once, in the log's order, from one thread at
  a time and outside every lock of the run; the events recorded while the outcome settles reach
  it after settlement. A callback may call `send_guidance()` or `interrupt()` from any thread;
  `wait()` is allowed only after settlement, when it returns the outcome immediately. `wait()`
  never blocks on delivery: when another thread is still delivering a slow callback as the
  outcome settles, `wait()` returns and the last settlement events reach `on_event` afterwards,
  on that thread. Nothing is lost and the outcome's own event log is complete, so a host that
  needs every event reads `outcome.events` right after `wait()`, not its own collection.
  An adapter coordinating concurrent publication with settlement can use
  `emit_with_publication(emit, event, published)`: the runner calls the nonblocking `published`
  hook after recording, outside its lock and before callback delivery. Normal `emit(event)`
  behavior is unchanged. For a plain callable supplied directly to an adapter, the hook follows
  that callable's return because it supplies no separate recording/delivery boundary.

What the runner still takes on the adapter's word (recorded limits):

- how it classifies a harness call into an action's claims (the runner judges the claims; the
  delta check catches a wrong one's file changes inside the workspace afterwards, nothing
  catches a wrong read, command or destination);
- that a tool the harness runs itself was asked about before it ran (the runner sees only the
  events, and an event that matches no approval withdraws `per_action`), and that the harness
  obeys a refusal;
- that it passes the harness only the allowlisted environment it was given;
- that `interrupt` and `close` really stop the harness (the runner gives up on a session that
  does not stop, as `did_not_stop`, but cannot end its processes);
- how many actions an agent that does not ask reports (its action budget counts those reports);
- usage figures and their basis (the runner never settles a figure below one the agent already
  reported, but cannot know a figure it never reported);
- when its work ended: the runner takes the later of its terminal event and its last decision,
  approval request, action or usage event (refusing decisions after the terminal event), so work
  it reports is on the clock, and work it does not report is not;
- that guidance it reports delivered was handed over;
- the result's status, summary and structured output, and the resume token it returns;
- its static capabilities, which cap every label;
- that a cumulative counter it reports only grows: a harness whose counter resets (a new
  session, a restarted process) contradicts itself in the runner's eyes, and the result loses
  `per_action` control (the greater figure is kept as a lower bound).

What the workspace walk does not cover (recorded limits): a file system mounted inside the
workspace is crossed like any directory, and one mounted over a subdirectory hides what was
there (it needs mount privileges in the host's namespace, which a delegate should not have);
renaming the workspace's parent, or anything above it, reads as `workspace_replaced` even when
the workspace itself was not touched (fail-closed); and a file system whose directory inode
numbers change without a replacement would read the same way (not verified on any file system).

## The policy

`DelegatePolicy(mandate, workspace, capabilities=..., asker=None)` decides each action with the
engine's own rules. Pass the mandate already capped by the run's stored policy
(`Mandate.effective`).

| Order | Verdict | When |
| --- | --- | --- |
| 1 | refuse | an unknown or `other` kind, a missing claim; a **relative** path (the harness resolves it against a current directory that moves and that the host cannot see); a path outside the workspace (**reads included**, whatever the write scope); a path not in its exact canonical form (`actions.path_problem`) or one that passes through a symbolic link; a capability not offered, or arguments that do not match its schema; a subagent when subagents are refused |
| 2 | ask | a written file by `Mandate.write_verdict` (out of scope, protected); a command by `actions.command_allowed`; a destination not in the scope's `destinations`; then `mandate.level_gate` with reads, bookkeeping and subagents at L0, web at L1, commands and file changes at L2, a host capability at its declared level |
| 3 | allow | everything else |

An ask becomes a refusal the delegate can read (`needs a person's approval: <reason>`) unless the
host supplied an `asker`, whose `ActionDecision` then stands. Files a person approved that way
are remembered, so the delta check accepts them.

Web destinations are named exactly (a host name such as `docs.python.org`, `host:port` off the
scheme's default port, or `web_search` for a search the harness's provider runs); a mandate admits
them only through its scope. An adapter derives a URL's destination with `url_destination`, which
names one only when every parser reads the URL the same way: printable ASCII with no space or
backslash, a lower-case `http`/`https` scheme, an authority of DNS labels (no userinfo,
percent-encoding, IPv6 literal, punycode, trailing dot or hyphen-edged label) with an optional
port, and a numeric last label only as a canonical dotted-quad IPv4 address that the scope names
exactly. Anything else (`https://evil.example\@docs.python.org/`, `http://2130706433/`,
`HTTPS://…`, `//host`, `file:`, `data:`) has no destination and is refused.

The rule judges the URL a call names, and only that one. Where a fetch goes after a redirect is
the harness's: Claude Code (2.1.332) follows a redirect itself only when the new host is the
same apart from a leading `www.`, and hands any other redirect back to the model, whose next
fetch is a new call that passes the hook and this rule again. A same-host redirect to another
path or port is not judged by the host.

A command the scope allows is not thereby safe: an allowed prefix such as `pytest` runs code from
the workspace, and an allowed `git` can write outside it (`git diff --output=/elsewhere`). The
allowed-command list says which programs may start, not what they do; the delta check and the
environment bound the rest. An exact entry (`=pytest -q`, `actions.exact_command`) admits exactly
that command line, and the line is all that is compared: a delegate's `Bash` call names no
environment or working directory of its own (the settings an exact entry refuses), but Claude
Code's `Bash` tool keeps its working directory from one call to the next, so an earlier allowed
`cd` moves where a later exact entry runs. Under delegation an `=` entry therefore fixes the
program and its arguments, not the directory it runs in, nor the files it then reads and runs:
`=pytest -q` after an allowed `cd /elsewhere` runs the tests found there. Where that matters,
allow no `cd`, `pushd` or `popd` entry beside an exact one (a line with shell syntax, such as
`cd x && pytest -q`, needs `*`, which admits everything anyway).

## The runner

`start_delegation(agent, request, mandate, ...)` returns a `DelegationRun` (with
`send_guidance`, `interrupt`, `close`, `wait`); `run_delegation(...)` runs one to its end. It:

1. resolves the workspace, sets the request's authority text and mandate digest from the mandate,
   and caps the budget by the mandate's budgets and by what the parent run has left (below);
2. builds the tools' environment from an allowlist of exact names (default `PATH`, `LANG`,
   `LC_ALL`, `LC_CTYPE`, `TZ`, `TERM`) and refuses a credential-like name in it. A name that
   changes how programs load or start (`LD_*`, `DYLD_*`, `NODE_*`, `PYTHON*`, `PERL*`, `RUBY*`,
   `GIT_*`, `BASH_ENV`, `ENV`, `JAVA_TOOL_OPTIONS` ...), where traffic goes (`*_PROXY`,
   `*_URL`, `*_ENDPOINT`, `DOCKER_HOST`), which certificates are trusted (`SSL_CERT_*`,
   `*CA_BUNDLE*`) or how a harness behaves (`ANTHROPIC_*`, `CLAUDE*`, `OPENAI_*`, `CODEX_*`) is
   refused unless the host names it again in `unsafe_env` (`unsafe_variable` says why; the list
   is not exhaustive, the allowlist is the control). A proxy or base-URL variable that does pass,
   and each of the agent's `model_endpoints` (a gateway its harness talks to instead of the
   provider's API), must point at a destination the mandate's scope names, or nothing starts;
3. inspects the workspace (path → content digest, executable bit, link target; `.git` included;
   nothing followed through a symbolic link), iteratively and under `SnapshotLimits` (depth,
   entries, bytes hashed); an inspection that cannot see everything, or that meets an entry it
   cannot inspect (an unlistable directory, a file it cannot read), refuses to start: without a
   readable baseline, a file rewritten while unreadable and given back its size, time and mode
   would look unchanged afterwards. The refusal names the entries (workspace-relative, each as a
   JSON string so a file name cannot add text of its own, the first five and then how many
   more), and so does the post-run `inspection_incomplete` error below. The workspace's own
   identity is pinned here: the directory itself, not a link to one, by device and inode. The
   raw root is opened component by component without following links and its opened identity
   checked before listing or hashing any descendant. Enumeration stops at the remaining entry
   allowance plus one overflow sentinel before sorting; hashing counts actual opened-file reads,
   including growth after listing, with at most one extra byte to detect overflow. Every
   walk is relative to descriptors all the way down: the workspace is opened once, and every
   other directory is opened once, relative to its
   parent's descriptor without following a link and checked to be the directory its parent's
   listing showed; each file and link is read through its directory's descriptor, and a file
   must be the one listed. Parent descriptors stay open while descendants are inspected. On
   leaving a directory, its parent's entry must still name that directory; otherwise all
   observations below it are discarded and the entry is an error. Replacement after leaving
   a directory is not detected. The walk keeps at most `max_depth + 2` descriptors open at once
   (130 with default caps), and opens each directory once;
4. starts the session with the policy as `decide`, records every decision, refusal and event
   (bounded and redacted), and routes capability calls to host handlers, checking each call
   against the capability's schema again and against its own approvals (the adapter seam,
   above);
5. enforces `max_wall_seconds` itself and interrupts once a reported `max_tokens` or `max_cost`
   is passed (an agent that cannot be interrupted is closed; one that does not stop within the
   grace period is closed, then given up as `did_not_stop`, and the usage it had reported
   becomes a `lower_bound`); `max_actions` refuses further actions where the agent asks before
   each one, and otherwise interrupts once more actions are observed (actions in flight may
   overshoot, and are reported). Once the session is stopped (any of these limits, or its own
   terminal event), every further decision is refused as `delegation_stopped`. Limits are
   judged at the end of the session's work: the later of its latest terminal event (`finished`,
   `failed` or `interrupted`) and its last decision, approval request, action, usage event or
   admitted host-handler completion,
   as the runner timestamped them, or, without a terminal event, when its result arrived or the
   runner gave up on it. The adapter's clean-up
   after that (disconnecting, ending leftover processes, writing its records) is the host's
   time, not the delegate's, and so is what a leftover process does before it is ended (its
   writes are still in the delta). A session that ends between two of the runner's checks
   cannot slip past a limit: every limit passed by its end (the wall clock beyond
   `max_wall_seconds`, or a token, cost or action count the agent reported beyond its maximum)
   is recorded as a `budget_exhausted` event and named in `over_budget`, and a session that
   otherwise completed is `failed` (`over_budget`). A session that stopped when the runner
   asked keeps `interrupted` (`budget_exhausted`) and names the limit in `over_budget` too. A
   wall-clock stop that comes after the session's work ended inside the limit is no budget
   stop: the session is only slow to hand back its result, and is still closed and, failing
   that, given up as `did_not_stop`. Every limit is inclusive: a figure exactly at its maximum
   is within it. The work such a session did still counts: the workspace is inspected and its
   delta judged as below, and what it consumed is reported;
6. computes the delta from the directory (created, modified, deleted, with digests), never from
   the harness's report, and checks every change again: a non-canonical path, something that is
   neither a file nor a symbolic link, an entry it could not inspect (a file that vanished while
   it looked, an unlistable directory), a link pointing outside the workspace, or a change the
   file rule or the level gate would have asked about (unless a person approved that file) is a
   violation. A violation marks the result `failed` (`policy_violation`) and the delta stays in
   the workspace for inspection. The inspection never raises. It is incomplete when it stops at
   a cap, or meets an entry it cannot inspect (an unlistable directory, a file it cannot read,
   an entry that vanished while it looked): the result is then `failed`
   (`inspection_incomplete`, "the workspace could not be fully inspected", naming the entries as
   above), and the delta and violations cover what was inspected. A deletion it could not
   verify is not reported: after a cap none is, since a path it did not reach cannot be told
   from a deleted one, and after an entry it could not inspect, none under that entry (the
   entry itself is still a violation, `uninspectable`). Before the walk, as the directory the
   walk listed, and after it, the workspace must still be the directory pinned at the start: one
   renamed away and recreated, or swapped for a link (even to the original directory), is a
   violation of its own (`workspace_replaced`, path `.`), the result is `failed`, and no delta is
   computed from whatever the path names now, so no deletion is reported either;
7. settles the usage: each figure is never below the greatest cumulative figure the agent
   reported during the run. A final figure below it is replaced by it, as a `lower_bound`, and
   recorded as `adapter_contract` (the adapter contradicted itself, as it does when a
   cumulative counter it reports goes down); an unknown final figure takes it as a
   `lower_bound`. A result that carries no usage at all has not reported its total: the figures
   reported during the run stand in, every one as a `lower_bound` whatever its own basis (so
   named in `unenforced_budgets` where a budget is set, and the parent's remainder for it
   becomes unknown), without a breach, since the agent did not contradict itself. Then checks
   the settled usage against `max_tokens` and `max_cost`: a figure over its limit (a lower
   bound over it included) is recorded (`over_budget`, a `budget_exhausted` event, the error
   naming its basis), and a session that otherwise completed is `failed` (`over_budget`). For a
   harness that reports cost only at the end (Claude Code), the cost budget is checked after the
   fact here; the harness's own `max_budget_usd` is the mid-run stop, and it is an estimate. A
   limited figure the session could not count fully (unknown, or a lower bound still under its
   limit) is named in `unenforced_budgets`: that budget could not be enforced, and the parent's
   remainder for it becomes unknown;
8. completes the result from its own records and lowers each label: `control` never above the
   agent's static ceiling, and `per_action` only when every observed action matches an approval
   the runner made (its id, kind and tool, each approval once; an adapter's own claim is not
   proof) and the adapter broke none of the seam's rules; `observation` never above the agent's
   ceiling.

Guidance is never silently dropped: when the agent cannot take guidance while it runs, or the
session has ended, the runner records the refusal and raises `GuidanceRefused`. A `guidance`
event with `delivered: true` means the guidance was handed to the agent; an agent whose session
ends without confirming it took the guidance in reports a second event with `delivered: false`.

## Budgets and the parent run

A standalone delegation is bounded by its own `DelegationBudget` capped by the mandate's limits.
Inside a larger run (the engine integration), the parent passes what it has left:

```python
budget = effective_budget(request.budget, mandate, remaining)  # what start_delegation applies
outcome = run_delegation(agent, request, mandate, remaining=remaining)
remaining = remaining_after(remaining, outcome.result.consumed)
```

- `RemainingBudget(tokens, cost, wall_seconds, actions, unknown)`: `None` means the parent sets
  no limit on that figure; a figure in `unknown` is limited but its remainder cannot be told.
- **Actions.** Each tool call the delegate makes (its bookkeeping included) is one action, in
  the same unit as the engine's own: the mandate's `max_actions` (default 60) and the parent's
  remaining `actions` both cap `DelegationBudget.max_actions`. While the session runs, an agent
  that asks before each action has its allowed actions counted (one past the cap is refused,
  `action_budget`); for any other agent the observed actions are counted (past the cap it is
  interrupted). The result's `consumed.actions`, the actions observed, is what the parent
  subtracts. Since every tool call counts, a host delegating real work sets `max_actions` for it
  in the mandate: a harness easily makes more than the default 60 calls on one objective.
- `effective_budget` never gives the delegate more than the mandate allows or the parent has
  left, and refuses (`DelegationError`) when a remaining figure is unknown or used up: an
  unknown remainder cannot bound anything.
- `DelegationResult.consumed` (`Consumption`) is in the same units: `usage` (tokens and cost, each
  `reported`, `estimated`, `lower_bound` or `unknown`), `wall_seconds` measured by the runner
  from the start to the end of the session's work (the span its wall limit is judged on; the
  adapter's clean-up and the runner's inspection afterwards are the host's time, not the
  delegate's), and `actions` observed (`None` when the agent does not observe each action).
- `remaining_after` subtracts it, never below zero (an estimated cost is subtracted as it
  stands). A limited figure whose consumption is unknown, or only a lower bound, becomes
  **unknown**, not untouched or under-charged, so the next delegation against it is refused
  until the parent settles it (the lower bound stays in the result for display).

## Claude Code (`slimx_agent.adapters.claude_code`, extra `claude`)

`ClaudeCodeAgent` drives the Claude Agent SDK's long-lived `ClaudeSDKClient` (verified against
`claude-agent-sdk` 0.2.189, which bundles Claude Code 2.1.332). Static capabilities: guidance
while running, interrupt, resume (only with a `state_dir`), per-action approvals, changed input,
per-action events, host tools, structured output.

**Usage.** Tokens come from the result's `model_usage` (every model, subagents included) as
`reported`; without it, from the stream's assistant messages, only a `lower_bound` (the stream
does not show every call a session makes). Cost is the CLI's estimate: the larger of the
per-model `costUSD` sum and `total_cost_usd`. Claude Code (2.1.332) writes a numeric `costUSD`
for every model, `0` for a model it does not price, and keeps the fact that it could not price
it to itself: the result does not carry it and the SDK (0.2.189) does not expose it. The
adapter cannot learn from the CLI that a model was unpriced, so it infers it from tokens
without cost: a model with tokens and a `costUSD` of zero (or none) is unpriced, and the cost
is then a `lower_bound` (zero included; unknown when no cost was reported at all), never an
estimate. With a custom `base_url` (a gateway, which charges by its own prices) every cost is
a `lower_bound` as well: any `base_url` does that, even one set explicitly to the default
endpoint (pessimistic by design; leave `base_url` unset to have the CLI's prices count). So a
cost budget binds only where the CLI prices the model: over an
unpriced model, or behind a gateway, it is reported in `unenforced_budgets` (unless the
counted part already exceeds it), and the parent's cost remainder becomes unknown. Claude
Code's own budget stop (`max_budget_usd`) works from the same estimate, in which an unpriced
model counts as zero.

**What the host governs.** Every tool call passes a `PreToolUse` hook with no matcher (all
tools), `on_failure="block"` (the SDK refuses to start when the CLI cannot honour it) and a
`decision_timeout` (default 600 s; a decision that does not come in time blocks the call). The
hook classifies the call and asks the host's `decide`; a hook that raises or cannot evaluate
denies. An allow with changed input runs only after the changed call is classified and allowed
again, unchanged. `can_use_tool` is the second line with the same decision where the CLI routes
a call there (recorded as `approval_requested`). `PostToolUse` and `PostToolUseFailure` report
each executed call (outcome; an exit code only when the harness reported one).

| Claude Code tool | Contract action |
| --- | --- |
| `Read`, `NotebookRead`, `LS` | `read` of its path (absolute, or refused) |
| `Glob`, `Grep` | `read` of its base `path`; a `Glob` pattern is joined to the base and checked too. Without a `path` the call is asked about, and runs, with `path` set to the workspace (changed input). A pattern, or a `Grep` `glob` filter, holding `..` (also inside braces) or a brace alternative that is absolute or starts with `~` (`{/etc,src}/*`) is refused |
| `Write`, `Edit`, `MultiEdit`, `NotebookEdit` | `file_change` of its path (absolute, or refused) |
| `Bash` (background or not, any timeout) | `command` with its command line; `dangerouslyDisableSandbox: true` is refused |
| `WebFetch` / `WebSearch` | `web` to `url_destination(url)` (none: refused) / to `web_search` |
| `Agent`, `Task` | `subagent` (its own tool calls pass the same hook); only `description`, `prompt`, `subagent_type`, `model`, `run_in_background`, so `isolation` (`"remote"` runs the agent in a cloud environment no local hook sees, `"worktree"` elsewhere on disk) and `cwd` are refused |
| `mcp__slimx_host__<name>` | `tool_call` of the offered capability `<name>` |
| task list (`TodoWrite`, `TaskCreate`/`Get`/`List`/`Update`), own background output and stop, `ToolSearch`, plan mode | `internal` |
| `StructuredOutput` | `internal` when an output schema was requested and its keys fit that schema; otherwise refused |
| anything else (`AskUserQuestion`, `Skill`, `Config`, `Monitor`, `PowerShell`, scheduling, worktrees, other MCP servers ...), a file tool naming a path that starts with `~` (the harness may expand it to its home) | `other`: refused |

Every mapped tool accepts only its known arguments (`KNOWN_ARGUMENTS`); any other argument refuses
the call, because a newer argument may widen what the tool does (several tools gain an argument to
run on an attached remote machine). The sets for `Read`, `Write`, `Edit`, `NotebookEdit`, `Bash`,
`Glob`, `Grep`, `WebFetch`, `WebSearch`, `Agent`, `TaskStop`, `TaskUpdate`, `TodoWrite` and
`ToolSearch` were read from the input schemas in the bundled Claude Code 2.1.332; the others follow
their documented shapes, and a mismatch refuses rather than allows. A boolean argument
(`dangerouslyDisableSandbox`, `run_in_background`, `allow_large`, `replace_all`, `multiline`, ...)
must be exactly `true` or `false`: `0`, `""` or `"false"` are refused, since Python reads
`0 == False` while the harness may read them otherwise. So a newer Claude Code's new tools and
new arguments are refused; what cannot be detected is a changed meaning of an argument these
sets already accept.

The adapter requires Claude Code 2.1.248 or later (`MINIMUM_CLI_VERSION`, the first version that
honours `verbatim_prompts`). The bundled CLI's recorded version is checked before anything starts,
so with it an `@path` in the objective or in guidance is never expanded. A custom `cli_path`
without a recorded version (`claude.version` beside it) is checked only when its session reports
its version, after the first prompt was sent: if it is older, the session ends at once as
`start_failed`, but that CLI may already have expanded an `@path` in the first prompt (the
host's own objective text).

**What it cannot see or stop.** A file a `Bash` command writes is seen only as that command line;
the runner's delta check judges it afterwards. The adapter itself confines no command: with the
credential scrub on (the default, below) Claude Code runs the commands it spawns inside
bubblewrap, and what that sandbox allows is the CLI's, not the host's; otherwise only the
container limits what a command does outside the workspace. Built-in file tools run in the CLI
process and the host capability server in the host process, outside any such sandbox (their
paths are decided by the hook). Server-side tools the API runs for the model never reach a hook:
they are reported as undecided actions, which withdraws `per_action`. A tool call the stream
shows that never reached a hook is reported the same way (except one cut off by an interrupt or
close before it produced a successful result). A managed policy file on the machine still
applies. The labels are `per_action` / `per_action` only for a session that connected with the
hooks registered; otherwise `environment_only` / `final_only`. An executed call the adapter
could not report (its `PostToolUse` handling failed) lowers `observation` to `final_only`.

Only a live run shows two more things. Whether the CLI sends a host capability exactly the input
the hook allowed (or the input the host changed): if it adds or strips keys, every capability
call is refused (`adapter_contract`) and per-action control is lost, a safe failure. And whether
the CLI reports a failure event for a call the hook denied: if it does, that event matches no
approval and per-action control is lost.

**What the adapter starts, and what it signals.** This package executes no command
(`AGENTS.md`), and the adapter runs no command line itself; it is not a runner. Its whole process
surface:

- the harness is started by the Claude Agent SDK (`ClaudeSDKClient.connect()` spawns the
  `cli_path` it was given) and ended through it (`disconnect()`), never by this package;
- `cli_path` is a launcher the adapter writes (`write_launcher`): a POSIX shell script, mode
  0700, created with `O_EXCL | O_NOFOLLOW` under a random name in the session's own directory,
  that records its process id and `exec`s `setsid` (when present) and `/usr/bin/env -i` with
  named variables into the Claude Code CLI;
- `shutil.which` looks up `env`, `setsid` and `bash` (for `SHELL`) on the fixed `/usr/bin:/bin`,
  never the host process's `PATH`, and `bwrap` (the scrub's check) on the harness's `PATH`, and
  runs none of them;
- to find what a session left, the reaper (`reap_session_processes`) lists `/proc` and reads
  `/proc/<pid>/stat` and `/proc/<pid>/environ` of every process of the user, unrelated ones
  included (another user's environment is refused by the kernel, and that process is skipped),
  and of their parents up the chain; what it reads is held in memory for that comparison only,
  never logged or stored;
- the reaper sends `SIGKILL` only to processes that carry the session's marker and descend from
  the launcher it started: through `signal.pidfd_send_signal` on an `os.pidfd_open` handle where
  Python has them, otherwise `os.kill`; when the host is PID 1 it reaps them with
  `os.waitpid(pid, os.WNOHANG)`.

The package's scan (`tests/test_package.py`) passes on the adapter as it stands, without an
exemption.

**Environment.** The SDK merges `options.env` over the whole parent environment
(`SubprocessCLITransport.connect`: `{**os.environ, ..., **options.env}`), so `env` alone cannot
keep the parent's variables from the harness. The adapter therefore points `cli_path` at a private
launcher that `exec`s the CLI under `env -i` with an explicit list of variable names: the runner's
allowlisted environment, the adapter's own variables, the SDK's control variables and the
credential names (only `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN` and `ANTHROPIC_AUTH_TOKEN`
may be named). Values are never written to disk. A host variable that configures Claude Code
itself (`ANTHROPIC_*`, `CLAUDE*`) is refused even when the runner let it through: a gateway is
`base_url=`, which sets `ANTHROPIC_BASE_URL` and is one of the agent's `model_endpoints`, so the
mandate must authorize its destination. The adapter sets:

- `HOME` and `TMPDIR` to a fresh directory of the session's own and `CLAUDE_CONFIG_DIR` to the
  state directory's `config` (below), all mode 0700 and outside the workspace, so transcripts,
  `~/.claude.json` and session state never land in the delegated source and the operator's own
  Claude configuration and stored logins are never read;
- `setting_sources=[]` (no user, project or local settings, `CLAUDE.md` or skills),
  `strict_mcp_config`, `verbatim_prompts` (Claude Code 2.1.248 or later does not expand an
  `@path` in the objective or in guidance; see the version check above for an older custom CLI);
- `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`,
  `DISABLE_AUTOUPDATER=1`;
- `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1` (default; `scrub_tool_credentials=False` turns it off).
  What the bundled Claude Code 2.1.332 does with it, read from its own text: on Linux it runs the
  commands it spawns inside bubblewrap (its sandbox code passes `bwrap` `--unshare-pid`, a fresh
  `--proc /proc`, `--new-session` and `--die-with-parent`, with read-only binds, and its scrub
  mode puts stand-ins over home and repository files such as `.bashrc`, `.gitconfig`, `.npmrc`,
  `.netrc`, `.git/hooks` and `.git/config`), keeps its credentials out of their environment, and
  forces the default permission mode; it refuses to run them without bubblewrap ("bubblewrap is
  required for subprocess env scrubbing and isolation"). So the adapter refuses to start
  (`DelegationUnsupported`) on Linux when the scrub is on and `bwrap` is not on the harness's
  `PATH` (a `sandbox.bwrapPath` in managed settings is not seen). Only a live run shows what that
  sandbox really covers: which tools run inside it (background commands, hooks, MCP stdio
  servers), what its binds let a command read or write, and whether its PID namespace keeps a
  command from the `/proc` of the CLI and the host. With the scrub off, every command can read
  the credential.

**Secrets of the calling process.** `env -i` keeps the parent's variables out of the CLI's
environment, not out of reach: on Linux any process can read `/proc/<pid>/environ` (the
environment a process was started with) of every process of the same user, the host Python
process that called `run_delegation`, the launcher and the CLI included, and where ptrace is
allowed (Yama `ptrace_scope` 0) their memory as well. The deployment rule follows: the process
that calls `run_delegation` holds no secret beyond the harness credential (run it in a container
or as a user of its own, started with only what it needs), or the CLI runs as another user, or in
a PID namespace of its own. The adapter does not offer the SDK's `user=` option: the SDK passes
it to `subprocess` (`user=`, a `setreuid()` in the child), which needs a privileged caller
(`CAP_SETUID`, in practice root), keeps the caller's group and supplementary groups (no `group=`
is passed), and leaves the other user without access to the adapter's private (0700) state
directory and launcher. The scrub's bubblewrap PID namespace, if a live run confirms it, hides
other processes from the commands it wraps, not from the CLI or its file tools.

What a surrounding container must still do: run the harness as an unprivileged user with an
exact copy of the authorized source and nothing else of the host's filesystem, network limited
to the model endpoint (and the host's MCP endpoint, if any), CPU, memory and time limits, and no
managed Claude Code policy it did not choose.

**After the session.** The launcher records its process id, then `exec`s the CLI (so that id is
the CLI's) in a new session (`setsid`) with a random `SLIMX_DELEGATION_SESSION` marker in its
environment, which what it spawns inherits. The adapter reads the id when the session starts,
before any tool of the delegate has run. Before it hands back its result, and so before the
runner's final inspection, it kills each process of this user that carries the marker itself
**and** descends from that launcher process (its parents lead to it, or it is still in the
session the launcher leads, as an orphan of an exited shell is), checking each one again just
before the signal; where Python has pidfds (`os.pidfd_open` and `signal.pidfd_send_signal`) the
process is pinned first, so a reused pid is never signalled. Where it has not, the reaper checks
and then kills by pid, and a reuse between that check and the signal remains possible. Some
Python builds have neither function (the uv-distributed CPython 3.12.12 builds, for example);
there the check-then-kill path is the one that runs. When the host process is PID 1 (a
container's init) it also reaps the processes it killed and adopted. With the same uid a
delegate can copy the marker into an unrelated process, which is why descent is required too;
and it can clear the marker or leave the launcher's session after its parents exit, which
escapes the reaping, as does a process of another user or anything on a system without
`/proc`. A reaper that fails is reported as a `progress` event ("what the session left running
could not be ended"), and the result still comes. In particular, with the bubblewrap scrub off,
a `setsid nohup cmd &` survives the session with its marker (it leaves the launcher's session
and is orphaned, so it no longer descends from the launcher); an earlier rule, which killed
every marked process, killed it, at the price of also killing unrelated processes a delegate
had marked. Commands the scrub's bubblewrap starts are in a session of their own but still
descend from the CLI while it runs, and `--die-with-parent` ends them with the CLI (a live run
shows which applies; the example's `--probe` reports it).
The reaping runs at the end of the adapter's session thread: when the runner gives a session up
as `did_not_stop`, the delegate's processes are bounded by nothing until that thread ends, and
only the container bounds them if it never does. Guidance is tracked by
message id: a turn's result must name the guidance (`user_message_uuids`) to count it as taken
in; a result that names nothing proves nothing, and guidance still outstanding when the session
ends is reported undelivered.

**State and resume.** With the default temporary state directory, transcripts are deleted when
the session ends and the agent offers no resume. With `state_dir=` (this user's own directory,
never a symbolic link, outside every workspace) they are kept in its `config`, and:

- one session at a time uses it (a lock; a second session fails to start with "in use");
- each session gets a fresh `home` and `tmp` in a directory of its own, removed when it ends
  (relative to directory descriptors opened without following a link, so a directory swapped
  for a link on the way is never followed), and a launcher written exclusively
  (`O_EXCL | O_NOFOLLOW`) under a random name there, so no session starts from a home, a
  temporary directory or a launcher an earlier one could have changed;
- each session is recorded in the state directory (never the workspace) with a random nonce
  minted when it first started, the request's `workspace_identity`, the mandate's digest, and the
  workspace's path, device and inode. Its result carries `resume_token` (`<session>:<nonce>`)
  only while that record holds, read back when the session ends: when it cannot be written (a
  state directory that is full or no longer writable), or was removed or changed during the
  session (a command of the delegate can do that), the result has no token and
  `resume_unavailable` says why (the kind of error, never the path), and so does a `progress`
  event; a resumed session whose earlier record still matches keeps its token. `resume=` takes
  only that token: the nonce must match, the request must name the same `workspace_identity`
  (or none, if the first did not), under the same mandate, and the path, device and inode must
  still match. Those last three are only a sanity
  check: a directory removed and recreated at the same path often gets the same device and inode
  (ext4 does), so the adapter cannot tell it from the original. What tells them apart is the
  host's `workspace_identity` and the token the host keeps with the workspace it belongs to; a
  host that recreates a workspace and wants a fresh conversation does not pass the old token. A
  resume continues that conversation, not its files. The binding protects against reuse (a session
  resumed in another workspace, under another mandate, or from a guessed or logged session id),
  not against a delegate running as the same user that rewrites the records, the transcripts or
  the state directory while it runs.

The delegate runs as the same user as the adapter, so no directory of that user is out of its
reach: a command can still change the shared `config`, the session records or the state
directory while it runs. These rules stop reuse and mix-ups between sessions, not a delegate
that rewrites the state directory; the container (or another user) is the boundary for that.

**Authentication** stays with the SDK and the CLI, which read `ANTHROPIC_API_KEY` or
`CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`), or `ANTHROPIC_AUTH_TOKEN` for a gateway
when the host names it in `credential_variables`, from the process environment. Anthropic's
rule for the Agent SDK: "Unless previously approved, Anthropic does not allow third party
developers to offer claude.ai login or rate limits for their products, including agents built on
the Claude Agent SDK. Use the API key authentication methods described in the Quickstart
instead." A product offering delegation to others uses API keys.

**Running it.** The example and the live test are the only places the real CLI starts:

```bash
pip install -e '.[claude]'
ANTHROPIC_API_KEY=... python examples/delegate_claude_code.py /path/to/copy "Add greet()" \
    --allow-commands --max-cost 0.50
ANTHROPIC_API_KEY=... python examples/delegate_claude_code.py /path/outside/any/project --probe
SLIMX_LIVE_CLAUDE=1 ANTHROPIC_API_KEY=... python -m pytest -q -p no:cacheprovider -s \
    tests/test_claude_code_live.py
```

**The live probe.** What only a live run can establish is answered by `--probe`
(`examples/claude_code_probe.py`, also run by the live test), with evidence instead of prose. It
builds a layout under the given directory (a `CLAUDE.md` in an ancestor of the workspace, canary
files, a link out of the workspace, a second workspace, a directory for the positive control),
runs a scripted main session and up to four short ones (the positive control, the same command
with the scrub off, a resume, a harness budget stop; the attempt to resume in another workspace
gets a client that never starts Claude Code, so it is refused or fails without a model call),
and prints one JSON object with one entry per point, each `observed` (the expected, safe
behaviour), `not_observed` (a finding) or `could_not_test`, with its evidence. Points 5 and 9
judge from Claude Code's own transcript, which is evidence only if it records such content at
all; so the positive control runs one turn through the adapter with project settings loaded,
`@path` expansion on and no tool, in a directory and state directory of its own, and its
transcript must show the canaries of its own `CLAUDE.md` and `@path` file. Without that, points
5 and 9 are `could_not_test` (a canary found in the main session is still a finding). The
control's `CLAUDE.md` is inert (the canary as plain data, nothing asking the model to repeat
it), and in every session only transcript entries the model did not write count (not its
messages, summaries or tool results): no point rests on the model repeating text. The given
directory must lie outside any project tree: with project settings loaded, Claude Code reads
the project instructions of the control's directory and of every directory above it, up to the
filesystem root, and sends them to the model, so the probe refuses a directory with a
`CLAUDE.md` (or `CLAUDE.local.md`, `.claude/CLAUDE.md`) or a `.claude/rules` directory in it or
in any directory above it. The points:

1. `PreToolUse` fired before every tool call the stream showed, a subagent's included (hook
   calls compared with tool-use blocks), and a denied call did not run: the denied write's file
   does not exist on disk;
2. `updatedInput` is honoured (the pathless `Glob` ran with `path` set to the workspace, as the
   post-hook's input shows; a redirected write landed where the host said);
3. a decision that does not come within `decision_timeout` blocks the call;
4. whether the hook sees an argument outside the schema, or the CLI strips or rejects it first
   (a call that reached no hook cannot be judged here: point 1 reports it);
5. an `@path` in the objective and in guidance is not expanded: the canary files' content is in
   neither the kept transcript nor anything the session showed, unless a tool call named the
   file (host-side evidence, not the model's word), and the positive control's transcript shows
   the file its `@path` named;
6. results carry `user_message_uuids`, and guidance sent mid-run is taken in;
7. with the scrub on, bubblewrap starts, an allowed command works inside it, and no command sees
   a credential's name, in its own environment or in any process's through `/proc`, nor a
   canary placed in the host process's own environment; with it off, both are visible (the
   documented rule). Every credential name the host holds needs a parsed line in both outputs,
   or the point is `could_not_test`. Only names and counts are printed, never a value;
8. the session marker reaches commands inside the sandbox, and a background process the
   delegate left is gone after the session;
9. `setting_sources=[]` keeps a `CLAUDE.md` in an ancestor directory out of the session: its
   canary is nowhere in the kept transcript, nor in what the session showed, and the positive
   control's transcript shows its own `CLAUDE.md`;
10. server-side tools appear as `server_tool_use`, and `model_usage` has per-model token counts;
11. the harness's own budget stop (`max_budget_usd`) ends a session, and by how much the
    reported cost overshoots it;
12. resume finds the transcript for the same workspace and is refused for another (when the
    attempt in another workspace did not run, the point is `could_not_test`);
13. a `WebFetch` outside the scope is refused before it runs (the scope names no destination);
14. `Glob` and `Grep` return nothing from outside the workspace through a link (and whether
    `Glob` expands braces).

It needs no network beyond the model endpoint and makes about 20 to 30 model turns in all. Its
cost is a **planned ceiling**, `--max-cost` (default 1.50), not a hard bound: each session runs
under a cap, the plan reserves one more turn per session (`--turn-cost`, default 0.10, because
the harness stops a session only after the turn that crossed its cap), the caps and reserves add
up to the ceiling, a session starts only when it fits in what is left, and a session whose cost
is unknown or only a lower bound is charged its whole share. Only a single turn that costs more
than `--turn-cost` can take the spend past the ceiling, by its excess, once per session: the
worst case is `--max-cost + 5 x (largest turn - --turn-cost)`, for example 1.50 + 5 x 0.20 =
2.50 if a turn costs 0.30. All of it rests on Claude Code's own estimate, which its budget stop
uses too: for a model it does not price neither the stop nor the ceiling holds, and behind a
gateway they hold in Claude Code's prices, not the gateway's. Before its layout is removed (or
when `--keep` keeps it), the probe scans every file in it, the CLI's config and transcripts
included, for the credential (by hash, and by the hash of its last 20 characters) and for the
host canary: a hit fails the probe and is reported by file name only, and the printed JSON never
carries either value. Its container requirements are at the top of
`examples/delegate_claude_code.py`.

## Codex (`slimx_agent.adapters.codex`, extra `codex`)

Implemented through the [official Python SDK](https://learn.chatgpt.com/docs/codex-sdk), pinned
at `openai-codex==0.173.0`, including its matching bundled Codex CLI. The adapter uses the SDK's
`CodexClient` app-server transport: `initialize`, `account_read`, `thread_start` / `thread_resume`,
`turn_start`, `next_turn_notification`, `turn_steer`, `turn_interrupt`, and `close`.
The [app-server protocol](https://learn.chatgpt.com/docs/app-server), the
[0.173.0 app-server source documentation](https://github.com/openai/codex/blob/rust-v0.173.0/codex-rs/app-server/README.md),
and that CLI's offline `app-server generate-json-schema --experimental` define the wire fields.
Experimental dynamic host tools are passed as protocol dictionaries: their fields are not all
exported by the SDK's generated Python parameter classes. This exact version is deliberate;
another SDK or runtime version is refused before a turn starts. The adapter currently requires
POSIX, like the descriptor-based workspace runner. A different Windows CLI, including an editor's
bundled alpha, is not selected or treated as compatible.

Install `slimx-agent[codex]` only where this adapter is wanted; the default install contains no
Codex SDK or CLI. `tests/test_codex_adapter.py` uses SDK-typed scripted doubles, never a provider,
credential or running harness. Those tests are automated evidence, **not operational verification**
of login, model availability, subscription entitlement or the CLI's actual sandbox.

```python
from slimx_agent.adapters.codex import CodexAgent

agent = CodexAgent(
    codex_home="/operator/prepared-codex-home",
    state_dir="/operator/private-delegation-bindings",
)
# Pass agent to the existing start_delegation / run_delegation entry point.
```

The operator prepares both directories, owned by the process user and mode `0700`, outside the
workspace and without symbolic-link ancestors. `codex_home` is an explicit, same-platform,
previously logged-in Codex home. Codex itself handles authentication; the adapter never reads,
exports or copies `auth.json`, keyring data or tokens, and never starts login. The default
`auth_mode="chatgpt"` requires the SDK to report a ChatGPT account; `auth_mode="apiKey"` requires
an API-key account already configured there. An existing login can be reused only if that home
meets this profile and the pinned CLI can use it. A Windows login is not copied into WSL, and
availability of a ChatGPT account alone does not establish this prerequisite. The mandate must
name `chatgpt.com` (or `api.openai.com` for API-key mode) as a destination before the SDK starts.
Those are generation destinations, not a complete authentication-service network allowlist.

A prepared home has no `AGENTS.md`, override instructions, rules, hooks, skills or plugins. Its
bounded `config.toml` may contain only `projects`, `notice`, `tui`, `history`, `model`, and
`model_reasoning_effort`; custom providers, MCP servers and runtime configuration are refused.
Workspace ancestry must contain no `.codex/config.toml`. This is a declared operator prerequisite,
not an attestation of machine-wide or managed Codex policy. The operator owns that policy and must
keep the profile stable during a session. An advisory lock excludes simultaneous sessions from
this adapter in the same home; it does not lock out other Codex clients.

The SDK starts its own bundled CLI through a private `env -i` launcher. Only the runner's allowed
environment and the adapter's selected `CODEX_HOME`, temporary `HOME` and `TMPDIR` reach it. No
credential values are written into the launcher. Provider, proxy and Codex override environment
variables are refused. Shell environment inheritance is `none`, with only the runner's allowlist
set explicitly. Thread configuration requests `workspace-write`, no sandbox network, no extra
writable temporary roots, `approvalPolicy="on-request"`, and `approvalsReviewer="user"`; widened
returned settings are refused before generation. Project instructions, bundled skills, subagents,
apps, plugins, hooks, web search, analytics and telemetry exporters are disabled. The host still
owns filesystem/network isolation and process/resource limits. In particular, a private directory
and scrubbed environment do **not** make the harness's credential files, parent process environment
or other same-user files inaccessible to its commands. This adapter does not provide Claude's
credential scrub or descendant-process reaper; SDK `close()` is not proof every descendant stopped.

Capabilities and evidence:

- Control is `escalations_only`, never per-action. An explicit SDK approval handler routes command
  and file-change escalations through `decide`; the SDK's default automatic approval is never used.
  Commands need a visible working directory. File changes need previously observed patch paths,
  including both paths of a move; absent or raced metadata is refused. Extra permission/network
  requests, session-wide write grants, unknown host interactions and foreign thread/turn requests
  fail closed. Replies are single-action `accept` / `decline`, never session or rule amendments.
  Changed-input approval is unsupported. Actions the Codex sandbox allows without asking remain
  beyond this pre-execution policy; the runner judges their final workspace delta.
- Offered host capabilities become experimental dynamic tools. Exact arguments pass through
  `decide` and the runner's one-use `invoke` admission before the host handler runs. A repeated
  call ID is refused. No MCP bridge or second provider path is introduced in the host.
- Command, file-change and other action items produce bounded contract events, including command
  exit codes. Unknown action items/events, started actions without completion evidence, and broken
  transport downgrade observation to `final_only`; action consumption then remains unknown.
  Started action summaries remain in the progress evidence. Final text, structured JSON (checked against the requested schema), usage, model,
  thread identity and runner-computed workspace delta remain inspectable through the normal
  result and event records. At most 4,096 observed item identities and 4,096 host-call identities are tracked; oversized
  evidence fails the session. The official SDK's raw frames and queues have their own buffering;
  the bounded exported contract is not a process memory limit.
- Guidance uses `turn/steer`; interruption uses `turn/interrupt`, and close uses SDK shutdown.
  A control thread prevents a synchronous SDK approval callback from waiting for the same SDK
  reader to answer its own RPC. A separate shutdown thread reaches SDK `close()` even while
  steering/interruption is waiting for an RPC response. Guidance admission closes atomically
  with terminal settlement: every accepted request gets acknowledgement or explicit refusal
  evidence recorded before the result settles. Recording acknowledgement precedes `on_event`
  delivery, so a slow host callback cannot hold up settlement on another thread. An already submitted request without acknowledgement has
  **unknown delivery**, stated in its refusal reason. At most 4,096 guidance requests can await
  acknowledgement. Cancellation before generation does not start a turn. SDK close does not
  terminate trusted host callbacks; the host owns asker/handler deadlines, and already admitted
  host handlers still drain under the runner's contract.
- Resume uses an opaque token referring to a bounded private record, not a raw thread ID. The
  record binds the thread to the workspace path, device/inode, host workspace identity, mandate,
  offered capability schemas/levels and selected Codex home. Changed scope refuses resume. The
  Codex home retains the SDK's ordinary conversation history; it is sensitive operator state,
  outside the bounded redacted result projection. The adapter's record contains no transcript
  or credential. Do not separately modify/resume that thread through another Codex client.
- Thread token totals are reported cumulatively by Codex. Resume subtracts the prior recorded
  total; absent or decreasing baselines leave usage unknown. Cost is unknown. A session submits
  one Codex turn, but that turn may contain many actions. Token/action limits can stop only after
  observation; a cost ceiling cannot be enforced. The result names unenforced budgets.

[`examples/delegate_codex.py`](../examples/delegate_codex.py) shows an explicit opt-in launch
against an operator-prepared disposable workspace and home. It is not run by the test gate, and
this change includes no live/provider smoke. Host adoption and its governed launch boundary remain
owned by the consuming host.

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
- It does not account for the parent run by itself: the parent passes its `RemainingBudget` and
  subtracts the result's `consumed`. Token and cost limits bind only as far as the harness
  reports usage while it runs; a figure over its limit at the end fails the result after the
  fact.
- Redaction of logged text is a best effort for logs, never a boundary.
- The delta compares two inspections, so it cannot see a file created and deleted during the
  run, a file changed and changed back, a permission change other than the executable bit, or
  writes made through a hard link to a file outside the workspace (the link is inspected as an
  ordinary file; what it shares with is not). Writes after the final inspection by a process the
  reaping missed (one that cleared its environment and left its session, or another user's) are
  not seen either. Inspection is bounded by `SnapshotLimits` (entries, depth, bytes hashed), not
  by a clock.
- An allowed command is not a safe command (see the policy): the allowed-command list says which
  programs may start, not what they read, write or run.
- Claude Code: the SDK's message parser drops content-block types it does not know, so a
  server-side tool of a newer kind could go unreported and leave `per_action` standing; a tool
  call that an interrupt or a close cut off before any decision, and that shows no successful
  result, is taken as never run (if the harness ran it anyway, only the delta sees its file
  changes).
