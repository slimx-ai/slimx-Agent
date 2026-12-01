# Changelog

Notable changes to `slimx-agent`. Before 1.0, a minor release may change behavior; every such
change is listed here with a migration note. The newest release heading must equal
`slimx_agent.__version__` (`scripts/check_version.py` enforces it). A version is a source
identity only until a tag or published artifact exists; see [`docs/release.md`](docs/release.md).

## 0.22.0 — unreleased (not tagged or published)

Objective mode. A run can now be an objective under a member's **mandate**, driven by a
host-supplied **decider**, through the same engine loop, store, registry, ledger seams and event
log as a plan run. Plan mode is unchanged: `tests/test_plan_equivalence.py` replays 23 plan-mode
drives and requires the exact store calls, events and outcomes the 0.21.0 engine produced.

### Added

- **Action descriptors** (`slimx_agent.actions`). Every dispatchable tool is a complete
  `ActionDescriptor`: effect level (`EffectLevel` L0–L5, fixed or derived from the arguments),
  required grant, idempotency class (`replay_safe` / `idempotency_keyed` / `manual`), resource
  claims (files written, commands, destinations), an argument JSON-schema subset, a label and an
  approval reason. An `ActionCatalog` refuses incomplete descriptors and duplicates; a host
  extends `contracts.BUILTIN_ACTIONS` with its own. The 41 built-in step types are descriptors
  reproducing their 0.21.0 tier, grant, capability class and reason exactly.
- **`run_command`** (built-in, `code_write` grant, never advertised to the portable planner): one
  command in the host's isolated runner. Its effect class derives from its parameters:
  `sandbox_compute` (offline, results only: L1, replay-safe), `working_copy_write` (offline, file
  delta applied: L2), `egress` (`network: "fetch"`: claims `package_registries`, which only an
  explicit mandate scope admits). Without visible arguments it gets its strictest profile, so its
  type-only plan tier is a hard gate. The host supplies the handler and attests the runner.
- **Mandates and the effect-level policy** (`slimx_agent.mandate`). `Mandate` (brief digest,
  actor, highest automatic level, grants, `ResourceScope`, consented per-use reads, review-mark
  handling, typed `Budgets`) with strict wire parsing (unknown fields refused) and a digest over
  its authority (budgets excluded). `evaluate` answers exactly one of `auto` / `ask` / `refuse`
  per action: a missing grant is refused (approval never supplies it), L3+ always asks, a per-use
  read asks without consent, a write outside the globs or to a protected path, a command or a
  destination outside the scope asks, above the automatic level asks. `Mandate.write_verdict`
  lets a host apply a command's file delta under the same rule.
- **Objective drive** (`slimx_agent.objective`, `engine`). `Decider`, `Decision`,
  `DecisionContext`, `ObjectiveHost`, `Observation`, `UntrustedText`, `Guidance`,
  `ProgressSignature`, `Usage`, `FinishVerdict`. The loop checks stop conditions, takes pending
  guidance, asks the decider, records the decision, then for each proposed action (persisted by
  the host as an ordinary pending step) evaluates it against the mandate, lets the host admit it
  (its receipt), invokes it, and observes it. Guaranteed: admission before invocation; the lease
  checked before every decision and dispatch; one action in flight (a batch the decider marks
  `independent` is recorded but still runs sequentially in this release); a failed action is an
  observation, not a run failure; guidance arriving at an action boundary supersedes the actions
  that have not started and reaches the next decision; guidance never changes the mandate.
- **Typed budgets and stopping** (AGENT-LIMIT): actions (default 60), wall-clock per drive
  (default 1800 s), decisions, tokens and cost when the host reports usage. A progress signature
  from the host after each batch; two unchanged signatures in a row pause with `no_progress`, and
  a decision that only repeats actions already run under the same signature pauses with
  `repeated_action`. `finish` is a request the host verifies; a rejected finish continues the
  loop. Every stop is a pause with a typed `reason_code` and a raise-and-continue path. Loop state
  survives a resume through the run's own `agent.decision.made` events.
- **Recovery by idempotency class.** In objective mode a `replay_safe` action whose outcome was
  not observed is retried once, under a new retry generation the host opens, and recorded
  (`agent.action.retried`). Every other class still ends the drive for the host's records.
- **`every_action` approval policy** (AGENT-POLICY-001): no automatic level; every step stops.
- **Events:** `agent.decision.made`, `agent.guidance.applied`, `agent.mandate.asked`,
  `agent.mandate.refused`, `agent.mandate.revised` (host-emitted), `agent.run.no_progress`,
  `agent.action.retried` (35 event types). Objective budget pauses reuse
  `agent.run.budget_exhausted` with a typed `limit`.
- **Standalone wire protocol 2** (`http_objective`, `host_client`, `service`): objective runs
  call back the host's decider and objective seams (`/mandate`, `/decide`, `/guidance`,
  `/guidance/applied`, `/progress`, `/usage`, `/finish`, `/steps/{id}/admit`,
  `/steps/{id}/retry`), each carrying `X-SlimX-Agent-Protocol: 2`. Run snapshots may carry
  `drive_mode`; step snapshots may carry `arguments`. Protocol-1 callbacks are byte-for-byte
  unchanged. `/health` reports `protocol`.

### Changed

- The closed step-type list and the policy tables are gone: `ALLOWED_STEP_TYPES`, the family
  tuples, `policies._TIER_BY_TYPE`, `_GRANT_BY_TYPE`, `CAPABILITY_BY_TYPE` and
  `PREAPPROVABLE_STEP_TYPES` are derived views of `BUILTIN_ACTIONS`. `ALLOWED_STEP_TYPES` now
  includes `run_command` (42 names).
- `requires_stop` and `classify_step` are views of one effect-level predicate
  (`mandate.level_gate`). Each stored policy maps to an automatic level — `manual` and
  `review_checkpoints` L0 with review marks honored, `auto_complete` L2 — with identical answers
  for every stored policy (`tests/test_policy_matrix.py` changes only by the rows and counts the
  new action and policy add).
- The contract no longer says code execution is "deliberately NOT provided": execution is an
  action whose effect class the mandate governs and whose isolation the host must attest.

### Removed

- **`/internal/run-check`** and its shared-workspace runner. It executed in a mutable directory
  beside the service token and could never back an exact-snapshot result. Starting the service
  with `SLIMX_AGENT_ENABLE_RUN_CHECK` set now fails with an explanation.
  *Migration:* unset the flag and drop the workspace mount from the service; run commands through
  a host-side isolated runner as the `run_check` / `run_command` handler.

### Host migration (plan mode only, no behavior change)

Re-pin, then update the host's own vocabulary guards: `ALLOWED_STEP_TYPES` has one more name
(`run_command`, which a host need not register), `EVENT_TYPES` has 35 entries, and
`APPROVAL_POLICIES` has `every_action` (refuse it at the host route until the product offers it).

## 0.21.0 — unreleased (not tagged or published)

Opens the development line after 0.20.0. ControlRoom consumes 0.20.0 by exact source commit
(`dc04d360`), so every later behavior change carries this new version instead of altering what
0.20.0 names. Behavior changes are listed here as each one merges; until then 0.21.0 behaves
exactly as 0.20.0.

### Behavior changes

- **A step failure nobody reported no longer ends a run silently.** When a drive finds its first
  unfinished step already `failed`, the engine still fails the run without dispatching anything.
  It now also appends `agent.run.failed` for that step and calls `on_run_end(run, "failed")`,
  unless the run's log already holds `agent.run.failed` for the same step. Previously this path
  wrote only the `failed` run status, so a step the host had failed itself ended the run with no
  terminal event, no hook and, over the standalone service, no `/run-end` callback. A re-drive
  of a run whose failure an earlier drive reported is unchanged: no second event, no second
  hook. The check reads the run's events once, from sequence 0, on this path only.
  *Migration:* a host that writes a `failed` step itself, leaves the run non-terminal and then
  drives it now receives the terminal event and the hook once. A host that already appends its
  own `agent.run.failed` for that step sees no change.
- **A step left `running` is no longer re-entered once its grant is gone.** The permission gate
  covered `pending`, `awaiting_approval` and `approved` steps only, so a step an interrupted
  drive left `running` was dispatched again without a grant check. The engine now raises the new
  `RunningStepNotPermitted` (exported from `slimx_agent`) before the `running` transition and
  writes nothing for the step: no skip, no event, no hook. The standalone service maps it to
  409 on `/execute` and ends `/execute/stream` cleanly. A `running` step that keeps its grant,
  or needs none, is re-entered through the store exactly as before.
  *Migration:* a host that can revoke grants mid-run should treat this refusal as "resolve the
  step from your own records", the same as an unknown outcome. ControlRoom does not revoke
  grants after launch and resets `running` steps on resume, so it does not reach this path.
- **The permission gate now runs before the budget gate.** With `budget_max_steps` or
  `budget_max_wall_seconds` spent and only ungranted steps left, the engine used to append
  `agent.run.budget_exhausted` and pause, so a user had to raise a budget for steps that would
  only be skipped. Those steps are now skipped and the run completes. A run still pauses before
  the next step that would do work.
  *Migration:* none. A host sees fewer budget pauses, and only on runs that had nothing left to
  execute.

### Documentation and tests

- **The handler-exception contract is written down and pinned.** The README now tabulates what
  the engine does for `StepExecutionError`, `StepNotApplicable`, `StepActionPrepared`,
  `StepOutcomeUnknown`, any other `Exception`, and a non-`Exception` `BaseException`. One
  parametrized engine test proves each row on a store that accepts every write, so none of them
  depends on a host store refusing. No behavior change. A host whose admission failures are
  ordinary exceptions (ControlRoom's invocation-ledger conflicts are `RuntimeError`s) should
  raise `StepOutcomeUnknown` where it means "unknown".

### Approval copy

- **Approval reasons now describe the step they stop.** `policies.classify_step` used the model
  fan-out sentence ("Runs several models (slower/costlier and may use extra providers)…") as the
  default for the whole `review_recommended` tier, so the `agent.approval.required` event told
  users that a note, a task, a sandbox write, a data query or a device read runs several models.
  The tier default is now neutral, and every `review_recommended` and `hard_gated` contract type
  has its own reason. Only `compare_models` and `join_runs` mention model fan-out. Tiers, grants,
  stop decisions and the event shape are unchanged; only the `reason` text differs.
  *Migration:* a host or UI test that asserts on the old sentence for a type other than
  `compare_models` must be updated.

## 0.20.0 — unreleased (not tagged or published)

A hardening release built on the 0.18.0/0.19.0 standalone-fencing commits
(`6791590`, `61ae7af`, `fc6f4c5`), which it contains unchanged in history.

### Behavior changes (fail-closed)

- **Unknown step outcomes are no longer projected as failures.** A new engine outcome,
  `StepOutcomeUnknown`, ends the drive without writing a terminal step state or event and without
  retrying. The standalone remote handler raises it when the invocation callback fails
  (transport failure, host 4xx/5xx), or returns an unrecognized outcome or malformed envelope.
  Previously these became an ordinary `failed` step, which a host had to refuse when the tool
  might already have run. The service maps the drive end to the host's own 4xx, else 502.
- **Approval never bypasses a missing grant.** The permission gate now also re-checks an
  already `approved` step, so a grant revoked after approval produces an honest skip instead of
  a dispatch.
- **Unrecognized step statuses are refused.** The engine recognizes exactly `pending`,
  `awaiting_approval`, `approved`, `running`, `completed`, `failed`, and `skipped`
  (`contracts.STEP_STATUSES`). A step in any other status raises `engine.UnknownStepStatus`,
  and the drive ends with nothing written for it. Previously a status such as `queued` or
  `Pending` matched neither gate and was dispatched. The standalone store refuses such a
  snapshot as a `HostProtocolError`.
- **Stored grant and pre-approval values are read fail-closed.** Only a list/tuple/set of
  strings counts. A junk string no longer pre-approves by substring, and a mapping no longer
  grants its keys. Pre-approval remains limited to `web_search`/`web_fetch`.
- **Strict standalone wire parsing.** Run/step snapshots, event pages, `next_sequence`, and
  response bodies must have their documented JSON types; anything else is a `HostProtocolError`
  (a synthetic 502). Previously `bool("false")` could become an automatic approval and a
  malformed budget an unbounded one.
- **`/internal/run-check` is off by default.** It is registered only when
  `SLIMX_AGENT_ENABLE_RUN_CHECK` is set, and then refuses requests unless
  `SLIMX_AGENT_INTERNAL_TOKEN` is configured (there is no tokenless mode for command
  execution). Requests are validated strictly, and `timeout_seconds` must be a JSON number (422,
  with no process started); `run_id` must be
  a plain identifier whose resolved directory is a direct child of the workspace root. Output is
  bounded while reading, stdin is closed, and the whole process group is killed on every exit.
  The response gains `output_truncated`. This runner is still not an isolation boundary or an
  exact-snapshot runner.
- **The portable planner prompt advertises only executable types.** A type is offered only when
  its required grant is present, and `plugin_tool` is now never advertised (joining `mcp_call`,
  the netops writes, and `research_iterate`). The portable `MAX_STEPS` stays 12.
- **Execute endpoints validate their inputs.** Run ids must be plain identifiers; the provider,
  model, and base URL are bounded non-empty strings; `lease_generation` must be a JSON integer.
- **Hardening of the callback client.** It never routes callbacks through ambient proxy
  environment variables (`trust_env=False`), while a CA bundle configured through
  `SSL_CERT_FILE`/`SSL_CERT_DIR` is still honored exactly as before. It quotes host identities
  into single path segments, refuses empty and dot-only identities (which HTTP clients would
  normalize out of the path), and bounds error details to 500 characters.

### Added

- Typed engine boundary: `RunView`, `StepView`, `ProfileView`, and generic `RunStore`,
  `ToolHandler`, and `ToolRegistry` protocols (PEP 695), plus the `UNSET`/`UnsetType` sentinel
  and the `OutputRefs`/`EventPayload`/`HostId` aliases. The package ships `py.typed`.
- `SlimXAgentPlanStep.params` and `.input_refs` (optional, default `None`), so structured
  output keeps executable step data. `planning.advertised_step_types()` and
  `NEVER_ADVERTISED_STEP_TYPES`.
- `HostUnavailable` and `HostProtocolError` (both `HostError`); `policies.normalize_preapproved`.
- `contracts.STEP_STATUSES` and `engine.UnknownStepStatus`.
- `CAPABILITY_BY_TYPE` entries for `knowledge_retrieve` and `compose_report`, and a
  `plugin_tools` grant label.
- CI: a Python 3.12/3.13 matrix at the exact PR head, a version-agreement check, ruff lint and
  format, strict mypy, static-conformance fixtures, branch coverage with per-module floors, and
  build/install verification of the wheel outside the source tree.

### Fixed

- A non-ASCII `Authorization` header returned 500 instead of 401.
- An unset `SLIMX_AGENT_HOST_URL` returned 500 instead of 503.
- A disconnected SSE observer, or a closed event loop, could crash the drive thread. The drive
  now continues to its next durable stop.
- Documentation described core host adoption as future work, and the Dockerfile omitted the
  license file from the installed service image.

### Migration notes for hosts

- mypy users must parameterize registries they build, e.g.
  `ToolRegistry[Session, AgentRun, AgentStep, ExecProfile]`: an unannotated `ToolRegistry()`
  is reported as needing an annotation.
- A host that relied on the standalone engine writing `failed` after an invocation callback
  error now receives no terminal write. Its invocation ledger (or reclaim path) owns that step.
- `AgentRuntime.instantiate_template` is a documented compatibility exception (an actorless
  root launcher). Hosts may omit it, and it is expected to leave this protocol in a future minor.

## 0.19.0 — source `fc6f4c5` (never tagged)

- The standalone remote handler maps a host `prepared` outcome to `StepActionPrepared`, and the
  engine stops cleanly at a prepared action generation instead of projecting a terminal state.
- Consumed by ControlRoom by exact source archive; the manifest and `__version__` both read
  `0.19.0` at this commit.

## 0.18.0 — source `6791590` (never tagged)

- Standalone callbacks carry the execution-attempt lease (`X-SlimX-Agent-Lease-*`) on every
  request, per-execution and never as shared client defaults. The execute endpoints require a
  complete lease, and host 4xx refusals are preserved at the service edge.

## 0.17.0 and earlier

See the Git history of `main` through `bf227a6`. At that commit the manifest read `0.17.0` while
the runtime `__version__` still read `0.16.0`. 0.20.0 removes that class of drift by deriving the
manifest version from `__version__`.
