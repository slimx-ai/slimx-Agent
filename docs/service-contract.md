# SlimX-Agent service contract (protocol 2)

This is the HTTP surface of the standalone agent service, and the host callback API that service
drives. The service owns the engine loop only. It has no database or provider credentials, and it
drives the host's `/internal/agent-host/*` callback API for persistence, tool execution and, for
objective runs, decisions.

**Protocol versions.** Protocol 1 is the plan-mode callback set below. Protocol 2 (0.22.0) adds
the [objective-mode callbacks](#objective-mode-protocol-2) and two optional snapshot fields
(`drive_mode`, `arguments`). From 0.22.0 **every** callback, plan-mode ones included, carries
`X-SlimX-Agent-Protocol: 2`, and `/health` reports the service's `protocol`.

- A host that implements only protocol 1 keeps working for plan runs: the service makes no
  protocol-2 call unless a run snapshot says `drive_mode: "objective"`. Given an objective run,
  the service's first protocol-2 callback (`/mandate`) answers 404, 405 or 501 and the drive fails
  closed with `ProtocolMismatch` (409) before anything is written or dispatched.
- **A host must serve an objective run only to callbacks that carry protocol 2.** An engine older
  than 0.22.0 ignores `drive_mode` and would drive the run as a plan, without its mandate; a host
  answers such a callback with a refusal (for example 409) instead of the run snapshot.

## Auth

`SLIMX_AGENT_INTERNAL_TOKEN` is the shared bearer token. One value drives both directions.

- **Configured token.** The execute endpoints require `Authorization: Bearer <token>`. The
  comparison is constant-time and byte-wise, so a malformed header is a 401, never a 500.
- **Token characters.** Use a printable-ASCII token. Header values arrive decoded as Latin-1, so
  a non-ASCII token can never match; it fails closed with 401.
- **No token.** Leaving it empty turns execute auth off. This is the documented local-first
  compatibility mode.
- **Health.** `GET /health` is open and reports `auth_enabled`, so the host's deep health can
  flag one-sided configuration. It never returns the token.

The service's own callbacks carry the same bearer token, attached per request. They ignore
ambient proxy environment variables and honor a CA bundle configured through `SSL_CERT_FILE` or
`SSL_CERT_DIR`.

## Endpoints

| Endpoint | Body | Semantics |
| --- | --- | --- |
| `GET /health` | — | `{status: "ok", service: "slimx-agent", version, mode: "standalone", protocol, auth_enabled}`; `version` equals the installed distribution version |
| `POST /agent/runs/{id}/execute` | execute body (below) | Drive an **already-claimed** run to its next stop; `200 {run_id, status}` |
| `POST /agent/runs/{id}/execute/stream` | same | Same drive, streamed as server-sent events (below) |

The former `POST /internal/run-check` was retired in 0.22.0 (see [Command execution](#command-execution)).

`{id}` must be a plain identifier: `^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`.

### Execute body

| Field | Rule |
| --- | --- |
| `provider` | non-empty string, ≤128 characters |
| `model` | non-empty provider-native model id (for example `qwen3:8b`), ≤512 characters |
| `base_url` | string ≤2048 characters, or null |
| `lease_job_id`, `lease_token` | UUIDs; required |
| `lease_generation` | JSON integer ≥0 (not a string or boolean); required |

The host may send additional host-only profile fields; ControlRoom sends safe settings and the
profile id and name. They are accepted and ignored. `provider`, `model`, and `base_url` are
forwarded **exactly** on every callback, never defaulted or substituted. The host compares them
with its own authoritative routing and re-resolves everything else from its records.

### Execute responses

| Status | Meaning |
| --- | --- |
| 200 | The drive reached a stop: approval gate, pause, cancel, failure, or completion |
| 401 | Missing or invalid bearer token |
| 404 | The host has no such run |
| 409, other 4xx | The host refused a callback (for example a stale execution lease); its status and bounded detail are relayed |
| 409 | From 0.21.0, also: in a plan run, a step an interrupted drive left `running` no longer holds its tool grant. The step is neither re-entered nor skipped, and no callback writes anything for it. An objective run never re-enters such a step: it pauses (200) with `outcome_unknown` |
| 409 | From 0.22.0, also: the run snapshot names an unknown `drive_mode`, or the host serves an objective run without the objective callbacks (`ProtocolMismatch`); nothing is written |
| 422 | Invalid body or run id, or missing/incomplete execution lease; no callback was made |
| 502 | The host returned 5xx, a transport failure left no observed response, the host answered outside the wire shape, or a step outcome was not observed. In an objective run, a failing objective callback or an unobserved action outcome is a typed pause instead (200 with `host_error` or `outcome_unknown`); a failing store callback still answers here |
| 503 | `SLIMX_AGENT_HOST_URL` is not configured |

Error details are bounded to 500 characters.

## Execution-attempt callback fence

The three lease fields are all required on both execute endpoints. The service copies them to
explicit headers on **every** callback it makes for that execution:

| Execute body field | Callback header |
| --- | --- |
| `lease_job_id` | `X-SlimX-Agent-Lease-Job-Id` |
| `lease_token` | `X-SlimX-Agent-Lease-Token` |
| `lease_generation` | `X-SlimX-Agent-Lease-Generation` |

The host must validate that tuple against its current execution-attempt ledger on each callback.
The headers are per-request context, never shared client defaults, so concurrent runs cannot leak
or overwrite one another's lease. The bearer token authenticates the service; the lease tuple
separately proves that this worker still owns this particular execution attempt.

## Host callback API

The service calls these endpoints under `/internal/agent-host`. Every response is parsed
strictly: a field with the wrong JSON type is a protocol error, never coerced. Identities are
quoted into single path segments. An empty, `.`, or `..` identity is refused, because HTTP
clients would normalize it out of the path.

| Callback | Request | Response |
| --- | --- | --- |
| `GET /runs/{run}` | — | Run snapshot; 404 means no such run |
| `GET /runs/{run}/steps` | — | Array of step snapshots in execution order |
| `GET /steps/{step}` | — | Step snapshot; 404 means no such step |
| `POST /runs/{run}/status` | `{status}` | Run snapshot |
| `POST /steps/{step}/state` | `{status, error_set, error?, output_refs_set, output_refs?}` | Step snapshot |
| `POST /runs/{run}/events` | `{type, step_id, payload}` | Event |
| `GET /runs/{run}/events/next-sequence` | — | `{next_sequence}`: an integer ≥0 |
| `GET /runs/{run}/events?after=N` | — | Array of events with `sequence` > N |
| `POST /runs/{run}/steps/{step}/invoke` | `{profile: {provider, model, base_url}}` | Outcome envelope |
| `POST /runs/{run}/run-end` | `{status, profile}` | Any 2xx (ControlRoom returns 204) |

A **run snapshot** has these fields:

- `id` and `status`: non-empty strings;
- `approval_policy`: a string or null;
- `auto_approve`: a boolean or null (null means false);
- `allowed_tools_json` and `preapproved_tools`: arrays of strings, or null;
- `budget_max_steps` and `budget_max_wall_seconds`: integers or null;
- `drive_mode` (protocol 2): `"plan"`, `"objective"`, or null/absent (a plan run).

A **step snapshot** has these fields:

- `id` and `type`: non-empty strings;
- `status`: one of `pending`, `awaiting_approval`, `approved`, `running`, `completed`, `failed`,
  or `skipped`. Anything else is a protocol error, and the step is never dispatched;
- `title`: a string or null;
- `requires_approval`: a boolean or null;
- `arguments` (protocol 2): an object or null — the action's arguments as the decider proposed
  them, never a host's private step markers. The effect-level policy evaluates them. An action
  that reaches scoped resources and has no visible or valid arguments cannot establish its claims,
  so it is asked about, never admitted automatically.

An **event** is an object with an integer `sequence`.

**Presence flags.** `error_set`/`output_refs_set` make "leave unchanged" (`false`) distinct
from "clear" (`true` with `null`).

### Incremental plan reads

A plan host can advertise `"plan_window": "v1"` on the run snapshot. Without this field
the engine uses the existing step list. Objective execution continues to use its full history.
Paths below use the same callback prefix and execution-attempt headers as the other run routes.

* `GET /runs/{id}/plan-window` returns `{"step": null, "executed": 4, "revision": "2"}`.
  Replace `null` with the first step outside completed and skipped, in plan order.
  A failure still needs handling. Count completed and failed actions in the same snapshot.
* `POST /runs/{id}/plan-completion` accepts `{"revision": "2"}`. Under the current worker
  fence, recheck the run is running, the plan revision matches and no step is open. Commit
  completion and its single terminal event together. Reply `{"completed": true}` only for
  that transition. A false result makes the worker read again, including earlier reopened rows.

Reject unknown versions, foreign steps, malformed replies and ambiguous transport failures.
Never downgrade a failed negotiated read into a list read. If a completion response is lost,
inspect durable status before recovery. Hosts must separately reconcile post-completion work.
The terminal event alone cannot establish that the end hook or delivery succeeded.

### Outcome envelopes

| Host answer | Engine outcome |
| --- | --- |
| `{"outcome": "completed", "output_refs": {...} \| null}` | step `completed` |
| `{"outcome": "skipped", "reason": "..."}` | step `skipped` (honest skip) |
| `{"outcome": "prepared", "reason": "..."}` | no terminal state; the prepared generation re-enters the gates |
| `{"outcome": "failed", "error": "..."}` | step `failed` |
| anything else | **no observed outcome** |

"Anything else" covers these cases:

- an unrecognized or missing `outcome`;
- non-object `output_refs`;
- a non-object or non-JSON body;
- a host 4xx or 5xx;
- a transport failure after which the host may already have run the tool.

In every one of these cases the engine writes no terminal step state or event. A plan drive does
not retry and ends; an objective drive retries a `replay_safe` action once (below) and otherwise
pauses with `outcome_unknown`, leaving the step `running`. The host's durable invocation record
owns resolution: it moves the step to a terminal state, or back to `pending` under a new
generation. In objective mode the engine never re-enters a `running` step on its own: every
drive that finds one pauses again (or spends the one replay-safe retry).

### No automatic retries

The service never replays a callback. A lost response to a mutating callback may or may not have
been applied, and only the host can tell. A failed read ends the drive without side effects.
The one engine-level retry is in objective mode: an action whose descriptor is `replay_safe` and
whose outcome was not observed is put back to `pending` through the `retry` callback (the host
opens a new retry generation) and dispatched once more — once per action, counted across drives
through `agent.action.retried`, except an L0 read (`capability: read`), which is retried once per
drive, so a read left unknown by a stopped process runs again on every resume.

## Objective mode (protocol 2)

A run whose snapshot says `drive_mode: "objective"` is driven by the host's own decider: the
service holds no model credentials. Every callback below carries the lease headers and
`X-SlimX-Agent-Protocol: 2`. A drive reads `/mandate` before it writes anything.

| Callback | Request | Response |
| --- | --- | --- |
| `GET /runs/{run}/mandate` | — | The run's mandate (below), read before the drive writes and at every decision and action boundary; 404/405/501 means the host lacks protocol 2 |
| `POST /runs/{run}/decide` | `{context, profile}` | A decision (below). The host persists proposed actions as `pending` steps before answering |
| `GET /runs/{run}/guidance` | — | Array of `{id, text}` pending member guidance (text clipped to 4,000 characters) |
| `POST /runs/{run}/guidance/applied` | `{guidance_ids, decision_id}` | Any 2xx; the host marks them applied |
| `GET /runs/{run}/progress` | — | `{workspace_digest, failing_checks?: [string], phase?: string, evidence?: string}` |
| `GET /runs/{run}/usage` | — | Cumulative totals: `{tokens: integer from 0 to 2**63 - 1 or null, cost: non-negative number finite as a float, or null}`; read only when a token or cost budget is set. A negative total, a boolean, a numeric string, NaN, an infinity or an integer too large for a float is outside the wire shape: the run pauses with `host_error` |
| `POST /runs/{run}/finish` | `{decision_id}` | `{accepted: boolean, reason?: string, deferred?: boolean}`; `deferred: true` (never with `accepted: true`) means verification is queued (below) |
| `GET /runs/{run}/steps/{step}/claims` | — | For an indirect write (`apply_patch_sandbox`): `{files?, trees?, writes?, commands?, destinations?}` (arrays of strings), or `null` when the host cannot tell — the action is then asked about. `files` are file claims, `trees` tree claims (below); `writes` does not say which, so its paths are read as trees. Read again before every dispatch; the answer is part of the action digest |
| `POST /runs/{run}/steps/{step}/admit` | `{verdict: {decision, reason_code, level, idempotency, effect_class, mandate_digest, action_digest}}` | Any 2xx admits; 403 or 409 refuses (the action parks for a member); anything else pauses the run with `host_error`. The host binds its receipt to both digests and refuses one that no longer matches its current mandate or action |
| `POST /runs/{run}/steps/{step}/retry` | `{reason_code: "outcome_unknown"}` | The step snapshot, back to `pending` under a new retry generation |

**Effective mandate.** The engine caps the host's mandate with the run's stored
`approval_policy` (the lower automatic level; a null or unknown policy caps like `manual`).
`mandate_digest` in the decision context, in asks and in admissions is the digest of that
effective mandate (`Mandate.effective(policy).digest()`).

**Decision context** sent to `/decide`: `iteration`, `mandate_digest`, `guidance_ids`,
`signature` (the progress-signature digest), `unchanged_signatures`, `executed_actions`,
`superseded_action_ids`, and:

- `observations`: `[{action_id, type, status, reason_code}]`, every action that settled since
  the last recorded decision, in the order the log settled it, rebuilt from the event log so a
  resumed drive loses none. `status` is `completed`, `failed` or `skipped`; `reason_code` names
  a skip's or a mandate refusal's reason, else `""`. The wire carries no observation text: the
  host's decider reads the transcript from the host's own records.
- `available_actions`: the action names the decider may propose now.
- `unavailable_actions`: `[{name, reason}]`, the registered actions withheld now (a grant missing
  on the run or the mandate, or withheld by the host), so a decider can say why it does not use
  them.
- `finish_verdict`: the host's reason for not accepting the last finish (rejected or queued),
  until the next decision that is not a finish; empty otherwise.
- `first_of_drive`: `true` on the first decision of a drive. Files may have changed between
  drives, so a decider keeps only what it can show is unchanged then (the native strategy
  rechecks each file it remembers against the host's `WorkspaceView`, by content digest, and
  drops everything without one).
- `reflection`: `""`, or the stall a reflection turn answers (`no_progress` or
  `repeated_action`; below). It is new in 0.22.0 and always sent: a remote decider that refuses
  unknown fields must accept it (ignoring it is safe; the engine still pauses the stall).
- The derived progress signature (when the host reports none) includes, for each read that ran
  (fixed L0, `read` capability), the epoch it was observed in. An epoch ends only when an action
  that may change the world (not skipped or refused, not fixed at L0, not a command whose
  output references say `workspace_changed: "listed"` with `changed_count`, `deleted_count` and
  `direct_count` of 0) settles with an outcome the run had not seen before, and at a pause, an
  ask and the start of a drive. So a read repeated after a real change is progress, while a
  write, an edit, a command or a refused action repeated with the same outcome never is. An
  action the host names a repeat of an identical earlier one on a world that had not changed
  since (output reference `repeat_of`, `objective.REPEAT_OF_REF`) ran, but adds no outcome of
  its own: it is no progress whatever it reported. A step the engine did not run (skipped with
  `reason_code: "repeated_action"`) is left out too. This sees loops that repeat an outcome or
  a repeat; a loop whose outcome differs every time because it changes the world is new each
  time, and the run's budgets bound it.
- `mandate_summary`: the effective mandate in plain language, generated from the mandate by one
  function (`slimx_agent.mandate.describe_mandate`); it never comes from model output or
  observations. It says only what `evaluate` enforces: one line per available action with its
  rule (`mandate.action_rule`, checked against `evaluate` by property tests), and a token or
  cost budget only when the host's usage report lets the engine enforce it.

A decider whose own budget runs out (model calls, tokens, cost) raises
`objective.DeciderBudgetExhausted(limit, reason)`; the engine pauses exactly as for its own
budgets (`agent.run.budget_exhausted`, `budget_exhausted` with `limit`). A model port signals it
with `ModelRefused(reason, limit=...)`.

**Guidance** is taken before the next action that has not started — `pending`, parked on an ask
(`awaiting_approval`) or `approved` — and supersedes every such action: each is skipped with
`agent.step.skipped` (`reason_code: "superseded_by_guidance"`, `superseded_status`, `prepared`)
and listed in `superseded_action_ids` for the decider's next turn. A superseded step is closed:
its ask or admission binding is dropped, and whatever status a host writes on it later (a stale
approval, say) it is never dispatched again — it is skipped once more with
`agent.mandate.refused` (`reason_code: "superseded"`). An approval never carries over to a
re-proposed action, which is a new step. An action already dispatched (`running`) is never
superseded. `prepared` reports what the log shows about the step's current generation: `true`
for a two-stage action dispatched, prepared and re-parked before its commit (the commit never
runs, and the host discards the prepared effect); `false` when it never started or was retried
since; `null` when its last dispatch had an unknown outcome that the host resolved back to a
waiting status, because the log alone cannot tell whether anything was prepared.

**Decision** answer: `{decision_id, kind, actions?, reason?, independent?, rationale?}`.
`rationale` (a short reason for the decision, clipped to 280 characters) is recorded on
`agent.decision.made`.

| `kind` | Meaning |
| --- | --- |
| `act` | `actions` is an array of step snapshots, already persisted as `pending`, in order |
| `finish` | no actions; the host verifies through `/finish`. Accepted completes the run — unless a proposed action has not run, which pauses with `open_actions` instead; rejected continues; deferred continues (below) |
| `blocked` | no actions; the run pauses with `reason_code: "decider_blocked"` for a member, `reason` recorded as the pause's `detail` (clipped to 500 characters) |
| `failed` | the decider could not decide; the run pauses with `decider_failed` |

**One owner for proposed steps.** Every action in an `act` answer must be a distinct step the
store now holds as `pending` that no earlier decision proposed: the host persisted it for this
decision. Anything else (an existing step, a step the store does not hold, the same step twice)
pauses the run with `unpersisted_actions` before anything is recorded or dispatched. In process,
the `ProposalSink` port is that owner: a decider proposes `Proposal(type, arguments, title,
rationale)` and returns exactly the steps the sink created.

**Success dependencies (optional, version 1).** On `/decide`, the engine advertises
`X-SlimX-Agent-Dependencies: 1`. A capable host may reply with `dependencies_v1`,
an array ordered like `actions`, containing one list of earlier step IDs per action.
For example, `[[], ["collect"], []]` requires the first step named `collect` for the
second and leaves the third independent. Persist the corresponding `requires_v1`
array on **every** step snapshot before returning. Without engine support, split the
proposal at the dependency and wait for the outcome. Never drop a required edge.

Only a completed producer with a current result qualifies. A host supporting this
operation must return `verified_input_version_v1` on the producer's fresh step read
only while the original result, current input bytes and access still match. Bind that
version to the admitted effect and compare it atomically at invocation. Missing
proof causes a `prerequisite_unmet` skip. An uncertain invocation still pauses.
In process, expose `prerequisite_version(run, producer)` with the same guarantee.
A compatible sink advertises `supports_dependencies_v1 = True` and binds each
`Proposal.requires` tuple of one-based earlier external positions to persistent IDs.
The reference host verifies file reads and writes. Other inputs require a host
that can attest their current versions. Legacy ordered batches are unchanged.

**Recovery after publication.** Keep each decision's ordered step IDs, argument
digests and prerequisite lists together in the journal. Return the same step
order on every read. A missing, extra, duplicate, reordered or changed pending
proposal pauses the run before admission or finish, including when the host
persisted the publication but its acknowledgement was lost. Restore the
complete batch from the host's authoritative records and resume. A terminal
event or explicit skip accounts for the corresponding retired action. It cannot
substitute for a missing pending action. Keep separately queued verification
steps marked with origin `host` or `check` when interleaving them with proposals.

**Deferred finish.** A `/finish` answer with `deferred: true` says verification is queued (the
host added the actions it needs to check the finish): the finish is neither accepted nor
rejected, does not count toward the three rejected finishes, and the loop continues. Three
deferrals in a row pause with `finish_deferred`; an `act` decision or a rejection resets the
count, so a host cannot defer forever. Once the actions queued since a deferral have settled,
and no guidance is pending, the engine calls `/finish` again for the **same** `decision_id`
instead of asking the decider: the host still owns the verdict. That call is recorded on
`agent.decision.made` with `reverified: true` and is not a decision (no decision budget, and
what settled before it is still new to the decider). A finish's `agent.decision.made` records
the decider's `summary` and, when not accepted, the host's `verdict` (both clipped to 500
characters); `finish_verdict` in the next decision context carries that verdict.

Reverification precedes the admission checks for another model decision: reaching a decision,
token, cost or per-drive decision ceiling does not prevent settling work already performed.
The host may also settle existing evidence after the drive's wall budget expires. A rejected
verdict still needs the applicable budget before another decider turn; any new action the host
queues still passes its ordinary mandate, approval, action/time limits and lease admission.
Model-backed actions also check the same reported token/cost limits before admission, including
already approved actions; a free verification callback cannot admit another model send for free.
Pending guidance prevents this finish path, and pause/cancel and unknown-outcome handling remain
authoritative. After interruption between an accepted verdict and durable run completion, the
engine re-verifies that same finish against fresh host evidence instead of spending another model
decision or trusting the prior acceptance. Reverification neither records model usage nor creates
an extra counted decision. No wire migration or budget increase is required.

**Objective recovery.** The lease holder appends `agent.decision.started` before calling
`/decide`. Its version 1 payload binds a unique `attempt_id`, lifetime `iteration` and strategy
digest. Charge one decision per start, including interrupted and failed turns. A repair uses the
same iteration and a separate send reservation. Hosts own physical send accounting, must fence
proposal and checkpoint writes and must persist and replay these events in order. Remote hosts
also bind their strategy configuration and checkpoint version to the run.

Only `act` carries actions. Persist its entire ordered batch as pending. Do not truncate membership or dependency rows.
`agent.decision.made` publishes that batch and its disposition. A repeat stays skipped across
interruptions. A lost or malformed reply pauses with `decision_unobserved`. On resume the engine
skips unpublished proposals before draining the queue. An unresolved legacy proposal needs host
reconciliation. Preserve legacy decision records, counting each original decision once.
`agent.finish.requested` precedes host verification so an interrupted check can settle on the
same claim. Guidance acknowledgements must be idempotent by ID (up to 64 per turn).
`independent: true` remains advisory. Callback shapes are unchanged. Upgrade event consumers
before enabling this engine and finish or reconcile open runs before downgrading.

**Mandate** shape (unknown fields at any level are a protocol error):
`{brief_digest, actor, auto_level: 0|1|2|null, grants: [string],
scope: {sandbox, file_globs, protected_paths, allowed_commands, destinations},
budgets: {max_actions, max_decisions, max_wall_seconds, max_tokens, max_cost,
no_progress_limit}, consented: [string], honor_review_marks}`. Omitted budgets default to 60
actions, 1,800 seconds and a no-progress limit of 3; `null` clears a mandate limit, but the
engine's own ceilings (100 decisions and 250 actions per drive) always apply.
`max_wall_seconds` is measured per drive, from the drive's start: a resumed run starts a new
wall-clock budget, while actions, decisions, tokens and cost count across drives.

**Scope fails closed.** The host must state the scope and its protected paths. An omitted or
empty `scope`, or an omitted field inside it, is empty, and empty means nothing is in scope:
every write, claimed command and destination asks. There is no implicit `"**"`; a host that
wants the whole working copy sends `file_globs: ["**"]` with its `protected_paths`.

**Exact paths.** Scope is checked against the exact string the handler or host receives; the
engine rewrites nothing. A file path in an action's arguments (a claimed write, a `run_command`
`cwd` other than `.`) must be canonical — no whitespace at either end, no backslash, not
absolute, no empty, `.` or `..` segment, no trailing `/`, no NUL or control character — or the
action is refused (`invalid_arguments`). A `/claims` answer naming such a path is refused
(`invalid_claims`). `file_globs` and `protected_paths` must be canonical patterns by the same
rule, or the mandate is malformed. Unicode look-alikes of `/` and `.` are ordinary characters to
the matcher, as they are to POSIX. A path that `path`, `paths` or `new_files` names in any
other shape (a non-string entry, say) refuses the action; nothing is dropped. A descriptor that
claims from its arguments must close its schema at every depth (every position typed, every
object `additionalProperties: false` or a schema for a map's values, every array with `items`),
and its extractor must claim every property that names a path, nested ones and map keys
included.

**Two kinds of write claim.** The descriptor (or, for an indirect write, the host) says which
kind each written path is, and each kind has one rule, used by the policy and by
`Mandate.write_verdict` alike.

- A **file** claim names the path that changes: what `write_file` names (`path`, `new_files`),
  `files` in a `/claims` answer, and the observed file delta a host passes to
  `Mandate.write_verdict`. It is protected (`protected_path`) when the path itself, or any
  directory above it (each `/`-prefix), matches a protected pattern: `.git/hooks/pre-commit`
  under `**/.git`, `src/secrets/key` under `src/**/secrets`, `keys.d/id` under `*.d`,
  `src/checks.py/x` under `src/checks.py`. Nothing else: `src/main.py` is not protected by
  `**/.env*`, `*.lock`, `src/*.lock` or `tests/**`. It is in scope when it matches a
  `file_globs` pattern.
- A **tree** claim names a path that may be a directory whose contents change: what
  `stage_files` stages, `trees` (and the kind-less `writes`) in a `/claims` answer. It is
  protected when a protected pattern could match it or anything beneath it: it matches the
  pattern, or its segments agree with the pattern's **literal prefix** (the segments before the
  first one holding `*`, `?` or `[`) as far as both go and either a glob follows the prefix or
  the lengths differ (`tests` under `tests/**`, `src` under `src/*.lock`). A pattern with a glob
  in its first segment (`**/.env*`, `*.lock`) may match something beneath any directory, so it
  protects every tree claim (`stage_files ["src/main.py"]` asks under `**/.env*`: the path may
  be a directory holding `.env`). A tree is in scope only when a `file_globs` pattern provably
  covers everything beneath it: `**` (only `*`s), or a literal directory followed by `/` and
  only `*`s (`src/**`, `src/*`) when the tree is that directory or lies below it. Any other tree
  claim asks `out_of_scope`.

In protected patterns a segment made only of `*` (`**`, `***` …) followed by `/` may also match
no directory (`**/.env*` protects `.env`, `a/**/b` protects `a/b/x`); a pattern with more than
eight such segments protects every path. `file_globs` keep plain matching, so neither rule ever
widens scope. A `run_command` `cwd` is
where the command runs, not a claim: the command's writes are judged by the host's observed file
delta through `Mandate.write_verdict` (the file rule).

**Limits hosts must honour.**

- Matching is case-sensitive and exact to the code point. A host on a case-insensitive or
  Unicode-normalizing filesystem must canonicalize (case, NFC/NFD) before it claims a path.
- `*`, `?`, `[`, `~`, a leading `-` and `:(...)` are legal in a canonical path, so handlers
  treat paths literally: no shell, no git pathspec magic, `--` before paths.
- Reads are not path-checked; scope governs effects.
- Bidirectional-control and zero-width characters are not refused.
- Tree scope admits the directory path itself under `dir/**` (staging `src` under `src/**`).
- A replay-safe step guidance closed, which a host then rewrites to `running`, reaches the
  host's `retry` once (an unknown outcome) before the engine refuses it; it is never
  dispatched.

**Stops** are pauses with a typed `reason_code` on `agent.run.paused`: `budget_exhausted` (with
`limit`), `engine_ceiling` (with `limit`), `no_progress`, `repeated_action`, `finish_rejected`,
`finish_deferred`, `no_action`, `decider_blocked` (with `detail` when the decider gave a
reason), `decider_failed`, `decider_error`, `decision_unobserved`, `unpersisted_actions`,
`host_error` (with `callback` and the error's type: any objective callback above other than
`/decide` failed after the drive started — a 5xx, a transport failure, an answer outside its
shape), `outcome_unknown` (with `step_id` and `type`), `open_actions` (with `action_ids`: an
accepted finish while proposed actions had not run); and, recorded by a host that stops on it
(the reference host does), `interrupted` (with `running_action_ids` when an action was left in
progress: the person interrupted the process).

**Stalls and the reflection turn.** Before a `no_progress` or `repeated_action` pause the
decider gets one reflection turn: the next decision context carries `reflection` naming the
stall, and the decision is recorded with it (`agent.decision.made` `reflection`). A decision
whose actions all already ran under the same progress signature is not run: each action is
skipped with `agent.step.skipped` (`reason_code: "repeated_action"`), before the reflection and
at the pause alike, and the decision is recorded with `repeated: true`. If the reflection
decision changes nothing (its signature is unchanged again, or it proposes only actions that
already ran in this run, a revert included), the run pauses. A stall gets one reflection,
counted as a decision (and, for the native strategy, as model calls); progress, guidance or an
outside workspace change shown by the host's fingerprint resets it. A resumed drive restores it
from the decision log and gives an owed reflection first. A stall of writes, edits or commands
that had its reflection pauses again (`no_progress`) before the decider is asked; a drive is a
new epoch for reads only, so a read stall gets one new reflection per resume. An action the
mandate asks about parks at
`awaiting_approval` with `agent.mandate.asked`, which records the mandate and action digests; a
member's approval binds to them, and an approval or admission whose digests no longer match —
the mandate changed, the arguments changed, or an indirect write's resolved claims changed — is
evaluated again. Visible arguments that do not match the action's descriptor are refused before
any ask, so an approval never makes them dispatchable. A refused action is skipped with
`agent.mandate.refused`.

**Dispatch after admission.** In objective mode the engine rereads the ordered queue
after admission and again before entering the handler, after recording the running
transition. It checks the consumer identity, arguments, required edges, producer
references and versions, current grants, effective mandate and policy verdict.
A changed binding can withhold dispatch even after a start event. If the handler
was never entered, the engine can return its own running marker to pending and
pause without spending an invocation retry. Restore the authoritative proposal or
obtain a fresh decision as appropriate. These reads cannot close a race between
the last read and the effect. At invocation, the host must atomically compare the
current action and input versions with the exact receipt and authorization.

**Indirect writes: the host MUST execute exactly what it admitted.** For an action whose claims
the host declares (`apply_patch_sandbox`), the engine reads `/steps/{step}/claims` for the
initial verdict and rechecks the claims just before invocation. It binds them into the
`action_digest` it sends to `/admit` (or that a member's
approval carries). The engine cannot see what the handler applies. The host MUST therefore
freeze the staged content at admission and, when `/invoke` finds content that differs from what
was admitted, refuse to run it (answer with no observable outcome, or `failed` when nothing was
applied) — never apply the changed content. A host that skips this can apply files the mandate
never admitted, protected paths included, under an admission that named other files.

**Handlers.** A handler that cannot know whether its effect happened answers with no observable
outcome (or, in process, raises `StepOutcomeUnknown`); `failed` means the effect did not happen,
and the decider sees it as an observation.

### In-process hosts and the native strategy

The same drive runs in process against an `ObjectiveHost` (`slimx_agent.objective`). These
seams have no wire form; the HTTP host above keeps its callbacks.

- **`BaseObjectiveHost`** supplies inert defaults for every optional seam (no guidance, no usage,
  no claims, no admission, no observation text, nothing withheld); a host overrides `mandate`
  and `verify_finish` at least. `progress_signature` may return `None`: the engine then derives
  the signature from the log: the distinct actions that settled, with their outcomes and output
  references except the fresh `observation` reference (`objective.OBSERVATION_REF`), plus a
  digest of each one's `observation_text`. New content counts as progress; an identical repeat,
  such as re-reading an unchanged file, does not.
- **`world_fingerprint(run) -> str | None`** (optional, in process only) supplies fresh host
  evidence before a decision, after its model reply and after settled actions. An outside
  change resets repeat and reflection state; changes during actions only update the baseline,
  so metadata-only command loops still stall. A completed `list_files` with an exact `entries: 0`
  is a repeat while every fingerprint since before that listing is the same, even when other
  actions moved the progress signature; any change seen, a missing fingerprint, guidance or a new
  drive ends that. A mixed decision still runs whole. The engine persists the last fingerprint in
  `agent.decision.made` and `agent.run.paused` as `world_fingerprint` (string or null), and
  records a reset as `world_changed: true` on the decision or a pause before it, so a model
  budget refusal cannot lose the reset on resume. Missing seams, old events or
  unavailable fingerprints retain the existing outcome-based rule; in particular outside
  edits cannot be detected beyond the reference host's 20,000-entry or 128-MiB bound.
- **`available_actions(run)`** (optional) returns `{name: reason}` for registered actions the host
  withholds now; they reach the decider as `unavailable_actions` and stay refusable by policy.
- **`observation_text(run, step)`** (optional) returns the bounded, redacted text of a settled
  action's outcome, or `None`. The engine clips it to 16,000 characters and passes it as
  `UntrustedText` on `Observation.text`; a strategy keeps it apart from the objective, the
  mandate summary and guidance, and never follows instructions inside it. A seam that raises or
  answers outside its type pauses the run with `host_error`, like any other seam.
- **`LeaseLost`** may be subclassed by a host to carry its own lease details; the engine catches
  the base class.
- **The model port** (`slimx_agent.model`): `ModelPort.complete(ModelRequest) -> ModelReply`, with
  `ModelRequest.purpose` (`decide`, `repair`, `reflect` for a reflection turn, `compress`), declared
  `ModelCapabilities` (native action calls, JSON mode, context size) and `ModelReply.usage`, whose
  `None` fields mean "not reported", never zero. A port that refuses a call (a per-run cost or
  decision cap, a policy) raises `ModelRefused(reason)`; the native strategy turns it into a
  `blocked` decision, so the run pauses with `decider_blocked` and resumable state, never a retry
  loop. A transport failure becomes `decider_error` without retry. By default a request's
  `max_output_tokens` remains binding. Only when `output_reservation` is true may a host
  increase it after fitting the final request within all model, policy and run limits.
- **The native strategy** (`slimx_agent.native.NativeDecider`) is a `Decider` over a model port, an
  `ActionCatalog`, a `ProposalSink` and a `CheckpointStore`. It asks for native action calls,
  JSON mode or a fenced JSON block (the strongest the model declares). A `length` stop
  counts usage and pauses before parsing. Notes alone allow one correction. Only repeated
  format failures cause a downgrade after repair. The strategy answers
  `update_notes`, `read_observation` and `describe_action` itself (L0, never dispatched), keeps a
  rolling progress log and working notes in its checkpoint, and refers to oversized observations
  by reference instead of inlining them. Only observations and deferred reads carried by a
  request that got a reply are acknowledged; omitted entries remain owed, and entries that
  cannot fit even alone in their available section are named and released. A log entry may
  retain `unshown_text` (at most twice `observation_chars`) when no readable store reference
  exists; it is removed after acknowledgment and bounded by the rolling log. Older checkpoints
  default to no fallback excerpt, with no format-version change.

  Reserve output before fitting messages and tool schemas. Use the host's `request_fits`
  when supplied. The portable estimate uses `chars_per_token` and counts each non-ASCII
  character as a token. Keep the rules, reply format, full objective and mandate summary,
  accepted guidance, required notes and room for one action. If these cannot fit, raise
  `DeciderBudgetExhausted("context", ...)` before sending. Add optional material in priority
  order and close any observation block cut short. The next requests declare a bounded set
  of recently described or incorrectly called actions as tools.
- **Capability packs** (`slimx_agent.capabilities`) are descriptors plus handlers a host can
  register: `workspace` (list, read, search, write, edit; every path confined to one directory
  by walking directory descriptors without following links, exact spelling only, regular
  files only, writes renamed into place; a whole-file read reports its `sha256`), `command`
  (`run_command` through a `CommandRunner` port the host supplies; the descriptor is the
  contract's own) and `notes` (`record_note`). A handler stores what it observed, redacted, and
  names it under the `observation` output reference. A command's output references are
  `exit_code`, `timed_out`, `changed`, `deleted` and `direct` (the runner's lists, bounded),
  `applied`, and `workspace_changed`: `"listed"` when the runner's report is complete, with
  `changed_count` and `deleted_count` (the changes kept: 0 when they were discarded) and
  `direct_count` (changes it saw made directly), or `"unknown"` when the runner says it could
  not list them all or a list is cut. Every command that is dispatched runs, and no earlier
  result is given in its place; a decision that only repeats actions already run on an
  unchanged workspace may be closed by the stall rule without running them (above). With a
  `CommandRepeats` (the host's own
  workspace fingerprint), a run that repeats an earlier one is recognised for the stall rule:
  the identical request (argv or line, `cwd`, `env`, `apply`, `wall_seconds`, the same
  mandate's digest; never one declaring egress, as declared), started on the same fingerprint
  as the earlier run, both runs leaving it as it was with a complete report naming no change and
  running to their end. The report is the first authority and the fingerprint the second: a
  command that reports a change or fails, and every handler not fixed at L0 that the host passes
  through `CommandRepeats.guard` (the reference host's writes and edits), forget every earlier
  run, so a run after a change is never a repeat. A repeat's output references add `repeat_of`
  (the earlier step), `repeat_exit_code` (its exit code) and `repeat_output`: `identical` only
  when neither output was cut and they are equal, `different` when what was captured differs,
  `unknown` when either was cut and the captured parts are equal; the engine counts it as no
  progress (above). When the fingerprint cannot be taken, recognition is off for the run.
  `workspace` (`objective.WORKSPACE_REF`) carries the fingerprint after a command; the derived
  progress signature leaves it out, so a fingerprint that moves while a command reports the same
  outcome is not progress by itself.
  The native strategy follows these reports: the files a complete report names leave its working
  set (a listed change without `applied: false` counts as kept, and counts that disagree with
  their lists make the report incomplete), an incomplete report retains explicitly reported
  kept/direct paths in the evidence and keeps only other files the host's view shows unchanged,
  and a complete report that names no change keeps it. A completed `write_file` or `edit_file`
  with no path in its proposal checkpoint counts as a change of unknown extent: earlier
  command/check evidence is stale, and only files the optional view shows unchanged stay
  (none without a view); no changed path is inferred from its observation text. A failed or
  skipped write/edit does not count as a content change. Any other settled action
  not fixed at L0 counts as a change of unknown extent. It states the standing evidence near the
  end of each request: the files the run changed and each command line as JSON strings, the last
  result of each distinct command (exit code, step, whether the workspace has changed since),
  for a repeat that it ran again, as which earlier step, both exit codes and whether the output
  is identical, and, built only from the host's check line and its check record, a finish check
  that passed on the current content; no command output appears there. A host may give it a
  `WorkspaceView` probe (`slimx_agent.native.ports`: a fingerprint and a digest per file), taken
  once per decision: a fingerprint that moved with no change the run knows of means the
  workspace has changed since every earlier command result, and only the files whose content
  is unchanged stay. The reference host's fingerprint covers every
  path and its type (directories, empty ones included), permission bits and modification times
  (nanoseconds, of every file, directory and link), file content and link targets (never
  followed), with size and modification time standing for content inside
  metadata directories; it is bounded (20,000 entries, 128 MiB of content), and its finish
  check compares the same fingerprint, unbounded.
- **The reference host** (`slimx_agent.reference`: `run_objective`, the `slimx-agent` command
  line) runs an objective on one directory without a host application; commands run only
  through a runner its caller supplies. Its finish check is a deferred verdict: it queues the
  check command as its own `finish_check` action, run by that runner, and decides that finish
  from the action's exit code. A check that passed on the workspace as it is verifies a later
  finish without running again; after a check that did not pass, a later finish runs it again
  (what it checks may lie outside the workspace), at most three executed checks in a row on the same
  content (`MAX_CHECK_RUNS`), after which a finish on that content is rejected on the last
  result without running it. Skipped checks and refusals without a result settle their own
  finish as rejected but neither spend the cap nor supply a reusable verdict. Its journal is the
  record of
  the run's configuration: `agent.run.created`, `agent.run.resumed`, `agent.mandate.revised`
  and `agent.budget.revised` carry the whole configuration (`config`) and its digest
  (`state_digest`), and `run.json` is written after, as their copy; when the copy and the
  journal's last record differ, the copy is rewritten from the journal (and the outcome says
  so), and a difference the journal cannot explain (an earlier version recorded only the
  digest) is refused. The state directory is protected only by file permissions: a process
  running as the user (any command on a runner that attests no isolation included) can rewrite
  it, and one appended journal line is enough to make the next resume restore a wider mandate.
  The command line's resume at least runs only the runner the person names (below); the
  mandate has no such protection, and only a runner that isolates commands from the state
  directory closes this.

## Command execution

This service executes no command. `run_check` and `run_command` are ordinary actions: the host
supplies their handlers through an isolated runner it attests, and the mandate governs their
effect class. For `run_command` the engine derives the effect class from the arguments and checks
their shape (an `env` of string names and values); the host owns what an environment may carry,
and its runner contract refuses credential and loader names such as `LD_PRELOAD`. The engine
keeps no environment denylist. The former `/internal/run-check` endpoint ran commands in a
mutable directory on a shared workspace mount, beside the service's token, and could never bind
a result to an exact snapshot; it was retired in 0.22.0. Starting the service while `SLIMX_AGENT_ENABLE_RUN_CHECK` is
set to any value now fails with that explanation. Remove the variable and the workspace mount.

The package itself executes no command either: it ships the `CommandRunner` port
(`slimx_agent.capabilities.command`), the `run_command` and `finish_check` actions and the
mandate's command rules, and no runner. A test scans the package source as a guard against
reintroducing a runner by accident, not a proof: it rejects direct imports of the modules that
start processes or a browser (`subprocess`, `pty`, `pexpect`, process pools, `webbrowser`;
aliased, or imported by a literal name through `importlib.import_module` or `__import__`) and
direct uses of the `os` functions that do (`os.exec*`, `os.spawn*`, `os.system`, `os.fork*`,
`asyncio.create_subprocess_*`), and the distribution check refuses a wheel that ships the
example runner. A host passes its runner to `run_objective(runner=...)`, and the command line
loads one with `--runner MODULE_OR_PATH:CALLABLE`, refusing a file inside the workspace, or a
module the import system would load from there, before any of it runs. A runner states what it
attests: `isolated = True` for an attested isolated runner; anything else is labelled "(no
isolation)", never replayed, and never admitted by a mandate's `*`. The package takes a
runner's attestation on its word: choosing a trustworthy runner is the host's responsibility.
The repository's `examples/local_runner.py` (not in the wheel) runs commands on the machine, as
the user, with no isolation; it is for disposable environments only and attests nothing.

A runner MUST:

- ask `writes_allowed` for every file before it keeps a change in the workspace, and keep
  nothing it refuses;
- run a command without `apply` so that its changes are not kept (on a copy, for example); a
  change here includes a modification time or permission bits moved without any byte changing
  (a check that rewrites its cache with identical content changes the workspace);
- stop a command at the request's `wall_seconds`;
- bound the output it returns;
- list every change it keeps in the workspace (`changed`, `deleted`) and every change it sees
  made there directly (`direct_changes`), or report `changes_listed=False`;
- return a `CommandResult` whose fields have the declared types.

A partial apply is not transactional: `changed` and `deleted` list only the paths successfully
kept, `applied=True` applies to those lists, and `not_applied` names the failure and paths not
kept; `changes_listed=False` keeps the report incomplete. With none kept, `applied=False`
retains its existing meaning. No result fields are added: `checked_result` checks every kept
path, `changed`/`deleted` references name the kept subset, and `workspace_change` reports
`unknown` without complete counts. The example snapshot includes the root as `.` (type and
permission bits, no modification time), counting it against the entry bound; `writes_allowed`
refuses `.` as a noncanonical file path and `checked_result` reports a host fault. An unreadable
or replaced root makes the report incomplete.

The package cannot ensure any of these, and checks what it cheaply can. It cannot tell a runner
that lists fewer changes than it made: the native strategy's working set then trusts that report
unless the host's fingerprint shows the change (repeat recognition also requires the
fingerprint unchanged). A runner that works in the workspace itself and lets a command touch a
file breaks the first rule: the reference host's finish check then never sees an unchanged
workspace, and a finish is never verified. It checks the shape of
what a runner returns before anything else: a `CommandResult` whose text fields are `str`, whose
change lists are lists or tuples of `str` (never a `str`), whose numbers are `int` (not
`bool`) and whose flags are `bool`; anything else is a host fault (below), never an unknown
outcome and never a partial check. It clips the output a runner returns to `MAX_OUTPUT_CHARS`.
It waits for the runner no longer than the command's wall limit plus `RUNNER_GRACE_SECONDS`
(30), or what remains of the run's wall budget when less;
past that the outcome is unknown (`StepOutcomeUnknown`: the run pauses resumably), the call is
not cancelled, and no other command goes through that runner in the process until it returns.
To bound the wait it calls the runner on a thread of its own, which goes on unwatched once the
wait ends. A host whose runner enforces its own deadline and must not be called from another
thread (its `run` uses state bound to the calling thread, such as a database session) builds the
pack with `command.pack(..., bounded=False)`: the runner is then called inline, on the drive's
thread (`run_inline`), with no wait bound, no grace and no "runner busy" state. The host takes
on what the bound did: a runner that never returns hangs the drive, so enforcing a deadline is
the host's. The shape check, the clipping, the check of every reported change against the
mandate and the interrupt below still apply; an interrupt then arrives inside the runner's
`run`, so the step is left in progress (an unknown outcome) after the runner is asked to stop.
The choice is made where the host builds its pack, never by a model, a mandate or the runner;
the reference host always waits bounded. (The reference host's model deadline, `DeadlineModel`,
is its own wrapper: the native strategy calls a model port on the drive's thread, and a host
whose port enforces its own deadline does not wrap it.)
It checks every path a runner reports changed in the workspace against the mandate's write
verdict: a change the mandate refuses, kept or made directly, or changes kept without `apply`,
is a host fault (`RunnerContractViolation`, an error starting `host runner fault`) that fails
the step loudly and is never treated as applied; the reference host then pauses the run
(`host_error`). When the person interrupts the process while a command runs, the package calls
the runner's `interrupt()`, when it has one, and sets its `interrupted`. The reference host
records any interrupt on the run (`agent.run.paused`, `reason_code: "interrupted"`, with
`running_action_ids`); one outside a command reaches nothing else, so an action under way is
left in progress (an unknown outcome) and a model call under way is abandoned, not cancelled.

The reference host stores the runner's reference with the run (`run.json`, journaled with the
rest of the configuration), and only a member's revision (`slimx-agent revise --runner`,
recorded) changes it. The runner is code the command line runs in its own process, so a resume
there must name it with `--runner`, resolving to the same file or module as the stored
reference (compared by identity, not spelling: the file each resolves to now, not its content,
which may have changed since): the code comes from what the person typed, never from the stored
reference alone; anything else is refused, naming the stored reference as the run's record has
it (the state directory: the person checks it before naming it).
A library host passes its runner object to `run_objective`, which refuses a `runner_ref`
different from the stored one. What the runner attests is journaled when the run is created
and at every resume; a runner that attested no isolation when the run started may not claim
isolation on a resume unless a member revised the run.

## Streaming

`/execute/stream` emits one `data: <event json>` line per durable event, in `sequence` order.
While a step is quiet, it emits a `: keepalive` SSE comment every
`SLIMX_AGENT_KEEPALIVE_SECONDS` (default 15). The stream simply ends when the drive stops,
including when it stops early on a host error or an unobserved outcome. The durable event table
is the source of truth for anything the stream did not show.

The stream observes; it does not own the run:

- **Disconnects are not cancellation.** When an observer disconnects, the drive continues in
  the service to its next durable stop.
- **Cancellation belongs to the host.** Cancellation and pause are the host's run-status
  authority, and the engine re-reads that status before every step and before declaring
  completion.
- **Process exit.** Stopping the service process stops a running drive. The host's
  execution-lease reclaim path owns that case.

## Boundary rules

- **Egress.** The host resolves provider profiles and enforces cloud egress before any request
  reaches the service.
- **Host ownership.** The host owns claiming, authorization, artifacts, reads, and quick state
  mutations.
- **Events.** Events are append-only with a per-run monotonic `sequence`. Payloads carry small
  references, never content (see `slimx_agent.contracts.EVENT_TYPES`).
- **Host-side work.** Planning calls, decisions and system-map extraction remain host-side because
  they require host-shaped context and model credentials. The plan rules themselves are the
  package's ([planner](planner.md)). This service drives plan runs and,
  through the decider callback, objective runs.
