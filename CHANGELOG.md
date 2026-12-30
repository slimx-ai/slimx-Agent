# Changelog

Notable changes to `slimx-agent`. Before 1.0, a minor release may change behavior; every such
change is listed here with a migration note. The newest release heading must equal
`slimx_agent.__version__` (`scripts/check_version.py` enforces it). A stack tag identifies the source a host selected.
See [release identity](docs/release.md) for the `v<version>` tag that marks an Agent release.

## 0.25.0

- Hosts can omit planner limits on requirement count and length. Existing explicit limits still apply.
- Hosts can use `slimx_agent.context` to resolve a request and fit authorized sources to the
  model input. Supply a provider, check access again at dispatch and keep action approvals separate.
- A repeated empty file listing can now be skipped when the workspace fingerprint was stable
  across the read and still matches. Hosts without fingerprints keep the previous behavior.
  No stored event migration is required.

## 0.24.0

- Planning prompts now describe the offered grants, valid step and file references, and which
  earlier results can reach automatic synthesis. Progressive prompts include supplied feedback.
  Hosts that record prompt snapshots should review these wording changes.
- Hosts that require iterative research can call `planner.with_research_checkpoint` before
  validating a proposal against the offered tools. Existing checkpoints are preserved.

- Adds one plan action, `apply_annotations`, to the `evidence_write` grant. It is a persistent
  L3 write with the same plan review tier as `create_note`. Existing actions keep their policies.
- Migration for hosts that opt into batch annotations: register a handler and bind each proposed
  window to an authorized source revision. Accept only earlier annotation calls from this run.
  Resolve and recheck the concrete write set at admission and dispatch. A plan marker by itself
  grants no authority. Hosts without that handler must not offer this action.

## 0.23.0

- New `slimx_agent.planner`: one versioned request (`PlanRequest`, contract 1) for the plan rules,
  prompt, reply schema, checks, build repair, research extension, step references and the
  Progressive document (`planner.graph`). The host still sends, retries, stores and approves. See
  [the planner](docs/planner.md).
- There is no default step limit. `PlanRequest.max_proposed_steps` is required and `None` means no
  limit. A number limits only what a model writes in one reply.

Migration, for code that imports `slimx_agent.planning`:

- `MAX_STEPS` (12) is gone, and `validate_plan(data)` no longer refuses a longer plan. To keep a
  limit, call `planner.validate_plan(data, max_proposed_steps=12)`.
- `build_planner_prompt` keeps its arguments and now returns the planner's ordinary prompt. Its
  wording changed.
- `repair_plan_data` renumbers `step_outputs` references when it drops a step, and `validate_plan`
  refuses a reference that names no earlier output.
- `AgentPlan`, `AgentPlanStep`, the errors and the `SlimX*` reply shapes are the planner's own
  objects under their old names. `SlimXOutcomeVerdict` and `build_self_check_prompt` are unchanged.

## 0.22.0 — unreleased (not tagged or published)

- Native decisions pause before parsing any reply stopped by the output limit, even a
  complete-looking action. Notes alone get one correction in the same format.
- `ModelRequest.output_reservation` defaults to false. Hosts can opt into reclaiming
  space for writes and full answers after fitting the final request. Existing hosts
  can continue using `max_output_tokens` unchanged.
- Objective decisions now consume budget at strategy entry. Resume closes unpublished and
  repeated actions, recovers pending verification and holds incompatible strategy state.
  The reference host pauses before a new decision when a model-call limit is reached or
  a required usage total is unknown. Repairs respect the same spending limits.
  Hosts must retain the new attempt and finish events. See [migration details](docs/service-contract.md#objective-mode-protocol-2).

- A late objective decision or failure cannot replace an authoritative cancellation with paused/completed state. Hosts still fence proposal and lifecycle writes atomically.

Objective mode. A run can now be an objective under a member's **mandate**, driven by a
host-supplied **decider**, through the same engine loop, store, registry, ledger seams and event
log as a plan run. Plan mode is unchanged: `tests/test_plan_equivalence.py` replays 23 plan-mode
drives and requires the exact store calls, events and outcomes the 0.21.0 engine produced, and the
plan vocabulary, tiers, grants and reasons are those of 0.21.0.

### Fixed

- Objective progress normalizes completed, certified empty workspace searches by path/glob scope
  and existing read epoch, so changing only the query or its diagnostic echo cannot reset a stall.
  The existing no-progress budget and one reflection remain authoritative. Native advice and menu
  order respond to empty-search stalls and recorded unsuccessful commands, keep offered-tool
  boundaries, and distinguish file changes from objective verification. No failure-text guessing,
  new cap or host-specific requirement records. Migration: checkpoints remain readable; retained
  empty outcomes can change subsequent stall timing, while exact action digests, authority and
  plan mode are unchanged. Version remains the untagged 0.22.0 candidate.

- Source omission metadata is structurally separate from action arguments. Workspace write/edit
  descriptors and portable handlers reject reserved diagnostic/reference-only text; native
  validation uses the existing single repair turn. Repeated invalid action arguments pause
  without an output-format downgrade; malformed formats retain their fallback. `literal_text: true`
  permits intentional literal text, including exact edits repairing historical corrupt markers, and is
  bound by the action digest. Empty, short, incomplete source and embedded examples stay valid.
  Hosts can reuse `slimx_agent.source_text.source_text_problem` when validating frozen input.
  Migration: old checkpoints remain readable; intentional marker-only writes/edits now need the
  flag. This remains the untagged 0.22.0 candidate, with no plan-mode or policy change.

- Native context assembly now tries complete retained material, preserves full objectives and
  accepted guidance, and deduplicates guidance by ID across retries. An optional host request-fit
  callback reuses exact serializer/tokenizer accounting; unknown model windows use an explicit
  administrative input bound rather than synthetic capacity. Reply reservations grow with coherent
  source material (including multibyte/JSON cost) and yield to required input when necessary.
  Fixed observation/file excerpts and unused first-turn reserves no longer discard fitting content.
  Migration: existing ModelPort implementations and checkpoints remain readable; previously lost
  guidance cannot be recovered. Hosts retain final admission, output ceilings and provider defaults.
  These corrections remain within the untagged 0.22.0 candidate; no policy or wire migration.

- An objective finish whose queued work already settled no longer needs unused model-decision,
  token or cost allowance merely to obtain the host's verdict. Deterministic settlement can also
  proceed after the drive's time/decision ceiling; any newly queued action retains its own
  execution gates, and model-backed actions check the shared reported token/cost limits before
  admission even when already approved. A finish accepted just before interruption is freshly
  verified on resume without another model decision. Guidance, cancellation, leases, source verification and
  unknown outcomes remain authoritative; plan mode and default budgets are unchanged. This
  corrects completion semantics within the unreleased 0.22.0 candidate, with no wire migration.

### Added

- **Optional official Codex adapter** (`slimx-agent[codex]`, `openai-codex==0.173.0` and its
  bundled app-server): escalation approvals through the mandate, offered host dynamic tools,
  observable action/result evidence, steering/interruption, scope-bound resume and structured
  answers. Requires an operator-prepared same-platform Codex home; never reads/copies credentials
  or starts login. Control is escalation-only; cost is unknown. SDK-typed offline tests and an
  independent optional-extra gate cover it; live authentication/runtime behavior is unverified.
  Host adoption remains separate. See [the delegation contract](docs/delegation.md).

- **Action descriptors** (`slimx_agent.actions`). Every action objective mode may dispatch is a
  complete `ActionDescriptor`: its real effect level (`EffectLevel` L0–L5, fixed, or derived from
  the arguments and never above the declared level), required grant, idempotency class
  (`replay_safe` / `idempotency_keyed` / `manual`), resource claims (files written, command
  lines, destinations — from its own arguments, or for an indirect write from the host at
  admission), required claim kinds, an argument JSON-schema subset and a label. For the 0.21.0
  plan vocabulary it also carries the **legacy plan tier** and plan-gate reason explicitly, so
  plan mode never moves when an effect level is corrected. An `ActionCatalog` refuses incomplete
  descriptors, duplicates and any schema keyword the subset does not enforce; a host extends
  `contracts.BUILTIN_ACTIONS` with its own.
- **Honest effect levels.** Thirteen built-ins sit at a level other than their plan tier implies:
  the shared project writes (`save_evidence`, `create_note`, `add_tag`, `create_work_item`,
  `link_work_item`, `promote_to_knowledge`) are L3 and always ask; the device change
  `netops_auto_apply` is L4; `code_search`, `code_read`, `spawn_run` and `analyze_data` are L1;
  `stage_files` and `package_patch` are L2. Plan mode still uses their 0.21.0 tiers.
- **Strict argument schemas** (`required`, `additionalProperties: false`) for the built-ins that
  reach scoped resources: `write_file` (`path` required; `new_files`), `stage_files` (`paths`),
  `run_check` (`command`), `run_command`, and `apply_patch_sandbox`, whose staged writes the host
  resolves (`ObjectiveHost.resolve_claims`).
- **`run_command`** (objective-only: not in the plan vocabulary, never in a model plan; `code_write`
  grant): one command in the host's isolated runner. Its effect class derives from its
  parameters: `sandbox_compute` (offline, results only: L1, replay-safe), `working_copy_write`
  (offline, file delta applied: L2; the host checks the delta with `Mandate.write_verdict`),
  `egress` (`network: "fetch"`: claims `package_registries`, which only an explicit mandate scope
  admits). It requires exactly one of `argv` / `command`, a working directory inside the sandbox,
  a string environment, and at most 1,800 s of wall time. The engine checks only the
  environment's shape; the host's runner contract owns which names it may carry (it refuses
  credential and loader names such as `LD_PRELOAD`).
- **Mandates and the effect-level policy** (`slimx_agent.mandate`). `Mandate` (brief digest,
  actor, highest automatic level L0–L2 or none, grants, `ResourceScope`, consented per-use reads,
  review-mark handling, typed `Budgets`), validated at construction and on the wire alike (unknown
  wire fields refused), with a digest over its authority (budgets excluded). Scope is required
  in process and fails closed on the wire: an omitted or empty scope puts nothing in scope, so
  every write and command asks; there is no implicit `"**"`. The run's stored
  `approval_policy` caps it (`Mandate.effective`: the lower automatic level of the two; a legacy
  or unknown policy caps like `manual`). `evaluate` answers exactly one of `auto` / `ask` /
  `refuse` per action: a missing grant (run or mandate) is refused, and approval never supplies
  it; visible arguments that do not match the descriptor are refused, for every descriptor and
  before any ask, so no approval can make them dispatchable; a descriptor that raises while
  evaluating is refused (`descriptor_error`); a file path the arguments name (a claimed write or
  a `run_command` `cwd`) or the host resolves for an indirect write must be in its one exact,
  canonical form — no whitespace at either end, backslash, leading `/`, empty, `.` or `..`
  segment, trailing `/`, NUL or control character — or the action is refused
  (`invalid_arguments`, `invalid_claims`); nothing is rewritten, so scope is checked against the
  very string the handler receives, and scope globs and protected paths must be canonical
  patterns too; a path argument the extractor cannot read (a non-string entry, say) is refused,
  never dropped, and a descriptor that claims from its arguments must close its schema at every
  depth (every position typed, every object `additionalProperties: false` or a schema for a
  map's values, which the subset now enforces; every array with `items`) to be registered, its
  extractor claiming every property that names a path; L3 and above ask; claims that cannot be
  established (arguments not visible, a required claim kind missing from an extractor's or a
  profile function's claims, an indirect write the host cannot resolve) ask; a write outside the
  scope or touching something protected asks, by the rule of its kind, which the descriptor
  (or the host) states: a **file** claim (`ResourceClaims.writes`: `write_file`, a host's
  `files`, a command's file delta through `Mandate.write_verdict`) is protected when the path
  or any directory above it matches a protected pattern (`.git/config` under `**/.git`), and is
  in scope when it matches a glob, so `src/main.py` stays automatic beside `**/.env*` or
  `*.lock`; a **tree**
  claim (`ResourceClaims.trees`: `stage_files`, a host's `trees` or kind-less `writes`) may be a
  directory, so it is protected when a protected pattern could match it or anything beneath it
  (it agrees with the pattern's literal prefix as far as both go where a glob follows or the
  lengths differ; a pattern starting with a glob protects every tree), and is in scope only
  under `**` or a literal `dir/**`; in a protected pattern an all-`*` segment (`**/`, `***/`)
  may match no directory (past eight such segments a pattern protects every path), while scope
  is never widened; claimed commands or destinations outside the scope ask; a per-use read asks
  without consent at its fixed L1; above the effective automatic level asks. Every verdict carries
  the effective mandate's digest and the action's digest, which for an indirect write covers the
  claims the host resolved.
- **Objective drive** (`slimx_agent.objective`, `engine`). `Decider`, `Decision`,
  `DecisionContext`, `ObjectiveHost`, `Observation`, `UntrustedText`, `Guidance`,
  `ProgressSignature`, `Usage`, `FinishVerdict`. Before any write a drive checks the lease, reads
  the mandate (which also proves the host speaks protocol 2) and restores its loop state. The loop
  then checks its stop conditions, takes pending guidance, asks the decider, records the
  decision, and for each proposed action (persisted by the host as an ordinary pending step)
  evaluates it, lets the host admit it (binding its receipt to the verdict's digests), invokes it
  and observes it. Guaranteed in objective mode:
  - the lease is checked before every store write and host call and after the decider returns,
    so `LeaseLost` means no further write;
  - every ask records the mandate and action digests; an approved or admitted action whose
    recorded digests differ from the current ones (the mandate changed, its arguments changed, or
    for an indirect write the files the host resolves — again before every dispatch — changed)
    is evaluated again and asked again when it is no longer automatic; a parked ask is
    re-evaluated on every drive and re-recorded when its digests change;
  - one action is in flight at a time (a batch marked `independent` is recorded, still run
    sequentially);
  - only failures the handler declares (`StepExecutionError`, which means the effect did not
    happen) are observations; `StepOutcomeUnknown` (the handler cannot know) and any undeclared
    exception are unknown outcomes;
  - an objective-host seam that raises after the drive started pauses the run with `host_error`
    (naming the callback); a host without `resolve_claims` makes an indirect write ask;
  - pending guidance taken at an action boundary supersedes every action that has not started —
    `pending`, parked on an ask, or `approved` — with `agent.step.skipped` recording the status
    it superseded and whether a two-stage action had already prepared its effect
    (`prepared: true`: the commit never runs and the host discards it; `null` when the step's
    last dispatch had an unknown outcome the host resolved, which the log cannot tell); a
    superseded step is
    closed, its binding dropped, and it is never dispatched again whatever status a host later
    writes on it (refused with `superseded`); an approval never carries over to a re-proposal (a
    new step, bound to nothing); an action already dispatched is never superseded; guidance
    resets the stall state and never changes the mandate;
  - only `act` decisions carry actions: `Decision`, the wire parser (an unobserved decision) and
    the engine all refuse a `finish` or `blocked` with actions, and an accepted finish never
    completes a run while proposed actions have not run (it pauses with `open_actions`).
- **Typed budgets and stopping** (AGENT-LIMIT): actions (default 60), wall-clock per drive
  (default 1,800 s), decisions, tokens and cost when the host reports usage, under engine
  ceilings a mandate cannot remove (100 decisions and 250 actions per drive). A usage report is
  a cumulative total: tokens a non-negative integer no larger than 2**63 - 1, cost a number
  that is finite as a float and non-negative, or null. A negative total would sit below every
  budget and keep the run going, so it is refused, like a boolean, a numeric string, NaN, an
  infinity or an integer too large for a float (`10**400`, which used to escape as an
  `OverflowError`): `Usage` refuses it at construction, the wire parser treats it as a
  malformed answer, and the engine checks the report again, so either path pauses with
  `host_error` (callback `usage`). One helper (`actions.finite_number`) owns the numeric check,
  so a mandate's `max_cost` and a schema's `minimum`/`maximum` refuse an oversized integer the
  same way (an invalid mandate; an incomplete descriptor). Unchanged progress signatures up to
  the no-progress limit (default 3) pause with `no_progress`; a decision that only proposes actions
  that already ran under the same signature pauses with `repeated_action`; three rejected finishes
  in a row pause with `finish_rejected`; an accepted finish over actions that have not run pauses
  with `open_actions`. A decider exception pauses with `decider_failed`,
  `decider_error` or `decision_unobserved`; a failing host seam with `host_error`; an unknown
  action outcome the engine may not retry with `outcome_unknown`. Every stop is a typed pause on
  `agent.run.paused`;
  after a budget pause the host raises the budget and executes again. Loop state survives a resume
  through the run's own events.
- **Recovery by idempotency class.** In objective mode a `replay_safe` action whose outcome was
  not observed is retried once per action (counted across drives), under a new retry generation
  the host opens, and recorded (`agent.action.retried`, written before the host is asked, so a
  retry whose answer is lost still counts). Every other class pauses the run with
  `outcome_unknown` and the step stays `running`. The engine itself refuses re-entry: a step a
  drive finds `running` was left by an earlier drive, so it is an unknown outcome too (the same
  one retry for `replay_safe`, otherwise the same pause, drive after drive) and is never
  dispatched again until the host resolves it from its records — a terminal state, or a new
  generation back at `pending`. This no longer depends on the store refusing the `running`
  transition.
- **`every_action` approval policy** (AGENT-POLICY-001): no automatic level; every step stops, in
  plan and objective mode.
- **Events:** `agent.decision.made`, `agent.guidance.applied`, `agent.mandate.asked`,
  `agent.mandate.refused`, `agent.mandate.revised` (host-emitted), `agent.run.no_progress`,
  `agent.action.retried` (35 event types). Objective budget pauses reuse
  `agent.run.budget_exhausted` with a typed `limit`.
- **Standalone wire protocol 2** (`http_objective`, `host_client`, `service`): every callback now
  carries `X-SlimX-Agent-Protocol: 2`. Objective runs call back the host's decider and objective
  seams (`/mandate`, `/decide`, `/guidance`, `/guidance/applied`, `/progress`, `/usage`,
  `/finish`, `/steps/{id}/claims`, `/steps/{id}/admit`, `/steps/{id}/retry`). Run snapshots may
  carry `drive_mode`; step snapshots may carry `arguments`. A host without the objective
  callbacks makes an objective drive fail closed with `ProtocolMismatch` (409) before any write.
  `/health` reports `protocol`.
- **Model port** (`slimx_agent.model`, core, no dependency): `ModelPort` with
  `ModelCapabilities` (native action calls, JSON mode, context and output size),
  `ModelRequest` (a `purpose`: `decide`, `repair`, `reflect`, `compress`; messages; offered
  `ActionSpec`s; an optional reply schema), `ModelReply` (text, `ActionCall`s, a stop reason) and
  `ModelUsage`, whose `None` fields mean "not reported", never zero. A port that refuses a call
  raises `ModelRefused(reason)`.
- **Native strategy** (`slimx_agent.native`): `NativeDecider`, a `Decider` that drives an
  objective with any `ModelPort`. Three output paths — native action calls, JSON mode, a fenced
  JSON block — chosen from the declared capabilities; one bounded repair turn names the problem
  with an unusable reply, then the strategy falls back to the next weaker path and keeps it.
  Strategy-internal L0 actions (`update_notes`, `read_observation`, `describe_action`) are
  answered without dispatch; `finish` and `ask_member` end the turn. The prompt is rebuilt each
  turn within a context budget: trusted material (rules, objective, mandate summary, guidance,
  action cards ranked by relevance, the withheld actions and why) in the system message;
  working notes, a rolling progress log and new observations in the user message. Observation
  text is untrusted: it is fenced in labelled blocks with the fence characters neutralized,
  never placed beside the objective, mandate summary or guidance, and an action it induces is
  still judged by the mandate. An oversized observation is excerpted with a reference the model
  reads with `read_observation`. State (output path, notes, log, guidance, seen observations)
  is checkpointed through `CheckpointStore`, so a fresh process resumes it. A refused model call
  is a `blocked` decision (`decider_blocked` with the reason as `detail`); a transport failure
  is never retried (`decider_error`). In-memory `MemoryCheckpoints` and `MemoryObservations`
  ship for tests and small hosts.
- **Proposal sink** (`Proposal`, `ProposalSink`): a decider proposes type, exact arguments,
  title and rationale; the host's sink persists them and returns the step rows, so persisted
  steps have one owner. The engine pauses with `unpersisted_actions` when a decision carries an
  action that is not a distinct, newly persisted `pending` step no earlier decision proposed.
- **Richer decision context**: `observations` (each action settled since the last decision,
  rebuilt from the log, with its status, reason code, a bounded `detail` and — through the
  optional host seam `observation_text(run, step)` — `UntrustedText` clipped to 16,000
  characters), `available_actions` and `unavailable_actions` (with reasons: a missing grant, or
  the optional host seam `available_actions(run)`), and `mandate_summary`, generated from the
  mandate by `describe_mandate`. The wire context carries all but the text. `Decision.rationale`
  is recorded (clipped to 280 characters). `ActionDescriptor` gains `description`, `returns` and
  `limits`.
- **Deferred finish**: `FinishVerdict(deferred=True)` (`deferred: true` on the wire) means
  verification is queued: neither accepted nor rejected, not counted toward the rejected
  finishes, and the loop continues; three in a row pause with `finish_deferred`.
- **`BaseObjectiveHost`** with inert defaults for every optional seam. A host
  `progress_signature` may return `None`; the engine then derives one from the log: the distinct
  settled actions with their arguments, outcomes and output references, **leaving out** the
  fresh observation reference (`objective.OBSERVATION_REF`, new on every run of an action) and
  adding a digest of the action's observation text from the `observation_text` seam. Re-reading
  an unchanged file is therefore no progress (it stops with `repeated_action` or
  `no_progress`), while reading changed content is.
- **Capability packs** (`slimx_agent.capabilities`, core): `workspace` (`list_files`,
  `read_file`, `search_files` at L0; `write_file`, `edit_file` at L2 claiming the file they
  change), `command` (`run_command` through a `CommandRunner` port) and `notes` (`record_note`,
  L0). Workspace paths are confined to the root: every operation walks from the root one
  directory descriptor at a time without following links (`O_NOFOLLOW`, `dir_fd`), so a
  component swapped for a link between a check and its use cannot redirect it; a path must be
  canonical and exist under exactly the spelling given (a spelling that differs from an
  existing entry only by case or Unicode normalization, such as `.GIT` beside `.git`, is
  refused, since a case-insensitive or normalizing filesystem would resolve it to that entry);
  no link is followed for reads or writes; only regular files are read or written (a named pipe
  or device is refused, checked again after a non-blocking open); a write goes to a temporary
  file renamed over the target, so a hard-linked file's other names, possibly outside the
  workspace, keep their content. Search matches literal text only (a regular expression could
  run for exponential time), optionally in files matching a glob. Reads, writes, listings,
  search results and kept output are bounded. POSIX only. Handlers store what they observed after a
  best-effort redaction of credentials of well-known shapes. The workspace pack's `write_file`
  is not the plan-mode built-in of that name: a catalog holds one of them.
- **No runner in the package.** The package executes no command (`AGENTS.md`): it ships the
  `CommandRunner` port, the `run_command` and `finish_check` actions, the mandate's command
  rules (`allowed_commands`, `=` exact entries, `command_settings`, the write verdict for
  applied changes), the `workspace_changed` references and the working-set and stall rules. A
  host supplies the runner and states through it what it attests (`isolated = True`, or the
  "(no isolation)" label, no replay and no `*`); the package takes that attestation on its
  word, and choosing a trustworthy runner is the host's responsibility. `tests/test_package.py`
  scans the package source as a guard against reintroducing a runner by accident, not a proof:
  it rejects direct imports of the modules that start processes or a browser (aliased, or
  imported by a literal name through `importlib.import_module` or `__import__`) and direct uses
  of the `os` functions that do, allow-listing nothing; a name computed at run time passes it.
  `scripts/verify_distribution.py` refuses a wheel that ships the example runner or anything
  from `examples/`. The repository's `examples/local_runner.py` (not in the wheel) is an example
  of a host's runner for disposable environments only: it runs commands on the machine, as the
  user, with no isolation, in a temporary copy of the workspace with a minimal environment
  (loader, interpreter, runner and credential-named variables refused), a wall-clock limit that
  kills its process group, output read as it streams with a hard cap, changes copied back only
  with `apply: true` and only where the mandate allows, and Ctrl-C (the package calls its
  `interrupt()`) ending a running command's process group. *Migration:* `UnisolatedLocalRunner`,
  `forbidden_variable`, `CommandInterrupted` and the runner limits (`MAX_OUTPUT_BYTES`,
  `MAX_STREAMED_OUTPUT_BYTES`, `MAX_APPLIED_FILE_BYTES`, `MAX_WORKSPACE_FILES`,
  `MAX_WORKSPACE_BYTES`) left `slimx_agent.capabilities.command` for that example.
- **What the package holds a runner to.** The `CommandRunner` port states what a runner MUST do:
  ask `writes_allowed` before it keeps a change, run a command without `apply` so its changes
  are not kept (on a copy), stop a command at `wall_seconds`, bound its output, and list every
  change (`changed`, `deleted`, `direct_changes`) or report `changes_listed=False`, and return a
  `CommandResult` of the declared types. The package cannot ensure these; it checks the shape of
  what a runner returns first (a `CommandResult` whose text fields are `str`, whose change lists
  are lists or tuples of `str` and never a `str`, whose numbers are `int` and not `bool`, and
  whose flags are `bool`; anything else is a host fault, never an unknown outcome and never a
  partial check), clips the output a runner returns (`MAX_OUTPUT_CHARS`), waits for a
  runner no longer than the command's wall limit plus `RUNNER_GRACE_SECONDS` (or what remains
  of the wall budget), after which the outcome is unknown and the run pauses resumably (no
  other command goes through that runner in the process meanwhile), and checks every path a
  runner reports changed against the write verdict: a change the mandate refuses, kept or made
  directly in the workspace, or changes kept without `apply`, is a host fault
  (`RunnerContractViolation`, an error starting `host runner fault`) that fails the step, is
  never treated as applied, and pauses the reference host's run (`host_error`). When the person
  interrupts the process while a command runs, the package calls the runner's `interrupt()`.
  The bounded wait calls the runner on a thread of the pack's own; a host whose runner enforces
  its own deadline and must not be called from another thread (a database session in `run`)
  builds the pack with `command.pack(..., bounded=False)`, and the runner is called inline on
  the drive's thread (`run_inline`): no thread, no wait bound, no grace, no "runner busy" state,
  and a runner that never returns hangs the drive (the host's deadline to enforce). The shape
  check, the clipping, the change check against the mandate and `interrupt()` stay. Only the
  host chooses it, where it builds the pack; the reference host always waits bounded.
- **The host runner comes from outside the workspace and belongs to the run.** `--runner`
  refuses a file inside the workspace, or a module (or a package above it) that the import
  system would load from there, before any of it runs: the module is located without importing
  it, and each place is judged by the identity of its directories, never by spelling. The
  runner's reference is stored with the run (`run.json` `runner`, covered by the journaled
  digest). `slimx-agent run --resume` of a run that has a runner must name it with `--runner`,
  resolving to the same file or module as the stored reference (compared by identity, as the
  workspace check is: the file each resolves to now, not its content), so the code the CLI runs
  comes from what the person typed and never from the stored reference alone; otherwise it is
  refused, naming the stored reference (as the run's record has it, which the person checks
  before naming it) and `revise --runner`, which records a change (`agent.mandate.revised`,
  `runner OLD -> NEW`). A
  library host passes its runner object and is unaffected. What the runner attests is
  journaled on `agent.run.created` and every `agent.run.resumed` (`runner`,
  `runner_attests_isolation`); a runner that attested no isolation when the run started and
  claims isolation on a resume is refused unless a member revised the run's runner.
- **Reference host** (`slimx_agent.reference`, core): `run_objective()` and `RunOutcome`,
  `reference_mandate()`, `ReferenceHost` (guidance inbox, transcript from stored observations, a
  deferred-verdict finish check), `StoreSink`, and the stores: `InMemoryRunStore` and
  `JsonlRunStore`, a JSON-lines journal replayed on open. Exactly one torn record is tolerated:
  a final line without its newline is cut away (or completed when it parses) before the next
  append, and any complete line that does not parse refuses the journal. A run holds an
  exclusive lock on its state directory (a second process is refused), step ids carry a random
  suffix so two writers can never mint the same one, and everything the host writes there is
  private (directories it creates 0700, files 0600). A state directory keeps the journal, the run's configuration, the strategy's
  checkpoint (which holds a bounded summary of each action's arguments, never the content it
  writes), redacted observations, notes and guidance; prompts only when asked
  (`record_prompts`).
- **`slimx-agent` command line** (`[project.scripts]`): `slimx-agent run` (workspace, objective,
  provider and model; `--scope`, `--protect`, budgets; `--runner MODULE_OR_PATH:CALLABLE`, the
  host's runner from outside the workspace, with `--allow-command` or `--check`; `--resume`,
  `--record-prompts`, `--json`) and `slimx-agent guide`. Without `--runner` no command runs.
  It prints the mandate summary first and exits 0 completed, 3 resumable, 2 for a usage or
  setup error.
- **`[slimx]` extra** (`slimx>=1.7.2`): `slimx_agent.adapters.slimx_model.SlimxModel`, a model
  port over a `slimx` client. It needs only a provider name, a model name and the provider's
  own credential variable, which `slimx` reads. Actions are offered as tools the library never
  runs; usage maps "not reported" to `None`; `max_calls` caps the calls and then refuses
  cleanly. The adapter module imports `slimx` only when used.
- **Native strategy feedback**: being asked again after a finish tells the model its finish was
  not accepted yet. The checkpoint, step titles and the transcript show a proposal's arguments
  as a bounded summary in which written content (`content`, `old_text`, `new_text`) and any
  long string appear by size and digest only.
- **Honest budgets and summary.** `describe_mandate(mandate, actions, run_grants=,
  enforced_budgets=)` states one rule per action (`action_rule`, property-tested against
  `evaluate`), never claims isolation, and lists a token or cost budget only when it can be
  enforced; the engine passes the available actions and the budgets the host's usage report
  supports. `ModelRefused(reason, limit=)` and `DeciderBudgetExhausted(limit, reason)` let a
  decider's own budget stop the run as a budget pause. The reference host meters every reply
  (`usage.json`, so a resumed run continues the count) and reports it through `usage()`; when a
  token or cost budget is set and the model does not report that usage, the run stops as a
  budget pause instead of running unbounded. `slimx-agent run --max-tokens`. Recorded prompts
  carry a reply's usage under `usage`.
- **The strategy spends its budget on progress.** A working set keeps the latest content of
  every file the run read (newest first, within a share of the context budget; the checkpoint
  keeps references, so a resumed run rebuilds it from the observation store): a file stays in
  context after the turn that read it, a re-read of unchanged content is answered "unchanged
  since #N" instead of repeating it (and is no progress for the stall rule), and a file the run
  writes or a command changes leaves the set until it is read again. Live run 2's recorded
  replies, replayed in order, now stop with `repeated_action` after 14 replies where the
  recorded run read `report.py` 30 times.
- **A deferred finish completes on the host's verdict.** Once the actions a host queued for a
  deferred finish have settled, the engine asks the host for its verdict on the same finish
  again (recorded on `agent.decision.made` with `reverified: true`, not counted as a decision)
  instead of asking the decider to finish again; guidance pending first goes to the decider.
  `agent.decision.made` for a finish records the decider's `summary` and, when not accepted,
  the host's `verdict`; `DecisionContext.finish_verdict` (also on the wire) carries that verdict
  into the next prompt.
- **A reason with every action.** On the native path every action's input gains a required
  short `reason`, which the strategy records as the decision's rationale (with the reply's own
  text) and strips before proposing: it never reaches a handler, and an action whose own input
  has a `reason` keeps it. A `reason` given to the strategy's own actions (`update_notes`,
  `read_observation`, `describe_action`, `finish`, `ask_member`) is taken the same way, never
  a reply to repair.
- **Outcomes from evidence.** The reference host renders what happened from the run's records
  (files changed with their sizes now, the finish check and its result, actions refused, model
  calls and tokens used) and shows the model's summary separately, labelled as its own words.
- **Budgets, pauses and the standalone human loop.** Every reference budget counts over the
  whole run, across resumes (actions, decisions, model calls, tokens); wall time stays per
  execution. `run_objective(max_model_calls=)` is stored with the run and metered across
  resumes, and the adapter's own cap is a `model_calls` budget too: a call cap pauses as
  `budget_exhausted` naming it, never `decider_blocked`. `decider_failed` carries what failed
  last as `detail` (bounded, control characters and fence markers removed). A pause prints what
  each budget has used. `slimx-agent pending | approve STEP | deny STEP --reason | revise`
  answer a parked action or change the mandate between drives, under the state lock; an
  approval is bound to the digests the action was asked under. Resumes are journaled as
  `agent.run.resumed` (who started the drive) and every mandate change as
  `agent.mandate.revised` (old and new digests, what changed, by whom); budget changes as
  `agent.budget.revised` (below).
- **`command_allowed`** matches a line that is exactly the shell-quoted form of an argv
  (`shlex.join`, every special character inside single quotes) by its tokens, so an allowed
  prefix covers `python -m inventory.report --currency 'kr '`; any other line with shell syntax
  still needs `*`.
- **Small local models.** A reply that writes one action as `{"name": ..., "arguments": ...}`
  (on the native path only as the whole reply, or in the JSON or fenced format) is understood, an empty
  `"finish"` or `"ask"` beside actions means "not now", and the transcript echoes the model's
  read calls in its own output format instead of a `Called: ...` line it then imitated.
- **Command-line hygiene and the finish check.** The command line makes itself non-dumpable
  (`make_process_undumpable`, Linux `PR_SET_DUMPABLE`) before it loads a runner, so a command
  the runner starts cannot read its environment through `/proc/$PPID/environ`. A runner may
  report that output passed its cap (`output_overflow`). The finish check is the host's own
  exact `finish_check` action, run by the host's runner, never an allowed command prefix that
  other commands could extend (the agent may run exactly the check line; see below);
  `run_command` is withheld while the mandate allows no command. Documented, not closed: a check
  runs tests the agent may have written; the provider key stays readable from a launching
  ancestor's environment and `/proc/<parent>/cmdline` shows the state directory (being
  non-dumpable covers the CLI process only); an allowed prefix admits any options after it;
  mount points inside the workspace are crossed by listing and search; a directory above a walk
  that is renamed during it carries the operation along; what a runner does (the example's
  `setsid` children outlive its kill) is the runner's.
- **Default protections** (any letter case): `.git`, `.githooks`, `.husky`, `.envrc`, `.env*`,
  `.vscode`, `.idea`, `.github/workflows`, `.gitlab-ci.yml`. Tests are not protected by default.
- **Prompt fencing.** Observation blocks carry a random tag per decision on their opening and
  closing lines, so text inside cannot close its fence; a `read_observation` reference outside
  `[A-Za-z0-9._-]` is refused, never echoed; working notes are labelled as the model's own
  earlier writing that may hold copied untrusted text.
- **Commands on a runner that attests no isolation** are described as such (`Run command (no
  isolation)`), are never replay-safe (an unknown outcome pauses, it is never retried), and a
  mandate's `*` (any command in an attested isolated runner) is refused with such a runner. The
  CLI strips control characters from everything model- or observation-derived it prints.
- **Text the engine never trips on.** An undecodable file name (a lone surrogate in Python) is
  listed escaped and marked, and reading or writing it is refused cleanly; observation text is
  stored with lone surrogates escaped; content and workspace digests hash bytes
  (`surrogatepass`, `os.fsencode`), so digests of valid UTF-8 names are unchanged. No host- or
  strategy-supplied text makes the engine's bookkeeping raise out of `execute_run` or leave a
  run `running` (tested with a lone surrogate in observation text, a step title, a rationale
  and a finish summary, over the in-memory and JSON-lines stores).
- **A working set that follows what the run knows.** `DecisionContext.first_of_drive` (also on
  the HTTP wire) tells the strategy a drive began. The working set follows a command's report,
  never what its runner attests: `run_command` and `finish_check` refs carry `direct` (the
  changes the runner saw made directly, bounded) and `workspace_changed: "listed"` (with
  `changed_count` / `deleted_count`, the changes kept, 0 when discarded, and `direct_count`)
  when the report is complete, or `"unknown"` when the runner reports `changes_listed=False` or
  a list is cut. The strategy drops exactly the files a complete report names, keeps only what
  the host's view shows unchanged after an incomplete one (or after any other settled action
  not fixed at L0, judged as the engine judges a world-changing action, not by a list of
  names), and keeps them all after a complete report that names no change. A listed change
  without `applied: false` counts as kept, and counts that disagree with their lists make the
  report incomplete. The example runner reports its direct changes (content, type, permission
  bits, modification times and link targets of every entry, a directory by its type and
  permission bits only, so a metadata-only change of a file is reported and checked against the
  mandate, while a lock file another process creates and removes meanwhile is not) and reports
  `changes_listed=False` when its bounded snapshot cannot cover the workspace, cannot read an
  entry, or a change could not be kept. Every entry counts against that snapshot's bound
  (the root as `.`, directories, links and special files as well as regular files), and the walk
  stops there. The mandate refuses `.` as a noncanonical file path, so a direct root change
  reaches `checked_result` and fails closed. A partial apply reports only the kept paths with
  `applied=True`, names the failure and unkept paths in `not_applied`, and remains incomplete;
  the strategy retains those known changes in its evidence.
  A completed write/edit recovered without its proposal's checkpoint path is also a change of
  unknown extent: earlier command/check evidence becomes stale, and only files the optional
  workspace view shows unchanged stay (none without a view). The strategy invents no changed
  path; a failed or skipped write/edit still does not count as a content change.
  A strategy given a workspace probe (`NativeDecider(workspace=...)`,
  returning a `WorkspaceView`: the host's fingerprint and a digest per file; the reference host
  gives one) takes it once per decision: at the start of a drive, and whenever the fingerprint
  moved with no change the run knows of (a person's edit), it keeps only the files whose
  content is unchanged (`read_file` refs carry the whole file's `sha256`) and records that the
  workspace has changed since every earlier command result. A runner that reports fewer
  changes than the fingerprint can see is not seen: the working set can then be stale until the
  file is read again.
- **Finishing on evidence.** Every request states, near its end and from the run's own
  records, the files the run changed, the last result of each distinct command and whether the
  workspace has changed since it ran, and, when the host's finish check passed on the current
  content, that the agent may finish. That section holds only what the host computed: step
  numbers, exit codes, enumerated words, and every file name and command line as a JSON string;
  no command output (it is in the fenced observations); the sentence that the check passed is
  built only from the host's check line (`NativeDecider(check=...)`) and its check record. An
  observation counts as shown only once a request carrying it got a reply: one omitted by a
  stopped drive or a tight context stays owed under the same budget rules as a new observation;
  so do reads asked beside actions, acknowledged individually. An entry that cannot fit even
  alone in its available section is named and released. Without a readable store reference,
  the log retains a bounded `unshown_text` excerpt until delivery; older checkpoints need no
  migration. A checkpoint written before
  this restores with nothing owed.
- **Every dispatched command runs; a repeat is no progress.** Every command that is dispatched
  runs, and no earlier result is given in its place; a decision that only repeats actions
  already run on an unchanged workspace may be closed by the stall rule without running them
  (below). The reference host keeps a
  `CommandRepeats` (`capabilities.command`), keyed on its own bounded workspace fingerprint and
  the mandate's digest, that only recognises repeats. A run is a repeat of an earlier run of the
  identical request (argv or line, `cwd`, `env`, `apply`, `wall_seconds`, the same mandate;
  never one declaring egress) when both started on the same fingerprint and both left it as it
  was with a complete report naming no change and ran to their end. The report is the first
  authority and the fingerprint the second: a command that reports a change or fails, and a
  write or an edit (through `CommandRepeats.guard`), forget every earlier run, so a run after
  a change is never a repeat. A repeat's output references carry `repeat_of` (the earlier step,
  `objective.REPEAT_OF_REF`), `repeat_exit_code` and `repeat_output`: `identical` only when
  neither output was cut and they are equal, `different` when what was captured differs, and
  `unknown` when either was cut (by the runner's or the package's cap) and the captured parts
  are equal. The engine leaves a repeat out of the progress signature, so it counts as no
  progress whatever it printed, and the strategy states in the evidence that the command ran
  again, as which earlier step, both exit codes and how the output compares. A command that
  prints the time, or reads a file outside the workspace, therefore still stalls on an
  unchanged workspace (after two runs and one reflection), while each of its runs really
  executes. The host's fingerprint after an action (`workspace`, `objective.WORKSPACE_REF`)
  is left out of the progress signature too, so a command that only moves a modification time
  on every run (through an absolute path, outside its copy) stalls on its repeated outcome. Past the
  fingerprint's bound nothing is recognised, and the outcome comparison of the progress
  signature alone applies. *Not in this change:* reusing an earlier result instead of running a
  command; a host whose runner guarantees that commands depend on the workspace alone could
  add that later as an explicit opt-in. The fingerprint (`reference.host.workspace_view`)
  covers every path and its type (directories, empty ones included), permission bits and
  modification times (nanoseconds, of every file, directory and link: a `touch` that reaches
  the workspace and changes no byte moves it; the example runner keeps only content and
  executable-bit changes of its copy under `apply`, so a touch in the copy does not, while a
  change a command makes in the workspace itself, metadata included but a directory's
  modification time, is reported as a direct change and checked against the mandate), file
  content and
  link targets (file and directory links, never followed), with size and modification time for
  content inside the metadata directories; it is bounded at 20,000 entries and 128 MiB of content
  (`FINGERPRINT_MAX_ENTRIES`, `FINGERPRINT_MAX_BYTES`; about 0.7 s per fingerprint at the bound,
  taken by command and strategy probes, plus engine probes before decisions, after model
  replies and after settled actions), past which it raises
  `WorkspaceTooLarge`, recognition is off for the run and the strategy goes on without a view.
  The finish check's "unchanged workspace" test (`workspace_digest`) is the same fingerprint
  without the bound, so a mode-only change makes the check run again; with a runner that runs
  commands in the workspace itself, a check that rewrites a file (a test cache) moves it on
  every run and the finish is never verified, which the runner contract forbids (a command run
  without `apply` keeps no change, modification times and permission bits included). The
  host's finish check runs whenever a finish needs it: when no check has run on the workspace
  as it is, and again for a later finish after a check that did not pass (what it checks may
  lie outside the workspace), at most three executed checks in a row on the same content
  (`reference.host.MAX_CHECK_RUNS`), after which a finish on that content is rejected on the
  last result without running it; a check that passed on the workspace as it is verifies a
  later finish without running again. Skipped checks and refusals without a result neither
  spend the cap nor supply a reusable verdict. A reply may batch up to
  `max_reads_per_turn` (8) fixed-L0
  reads beside `max_actions_per_turn` (4) other actions, and the strategy's own reads asked
  beside other actions are answered in the next request with room instead of costing a turn of
  their own.
- **For hosts: what changed in the command references and the wire.** `workspace_change(result)`
  lost its `runner` parameter. `changed_count` and `deleted_count` now count the changes kept
  (0 when they were discarded), and `direct_count` is new. A runner that attests no isolation
  may now report `workspace_changed: "listed"`: the report decides, not the attestation. A host
  that emits its own command references keeps the earlier reading where it is safer: a listed
  change without `applied` drops the file, and counts that disagree with the lists make the
  report incomplete (only the files the host's view shows unchanged stay; without a view, the
  whole working set goes). A command's output references may carry `workspace` (the host's
  fingerprint after it, left out of the progress signature) and, for a repeat, `repeat_of`,
  `repeat_exit_code` and `repeat_output` (`identical`, `different` or `unknown`).
  `DecisionContext.reflection` is on the `/decide` wire and always sent: a remote
  decider that refuses unknown context fields must accept it (ignoring it is safe; the engine
  still pauses the stall).
- **Stall detection that sees loops that repeat an outcome.** In the derived progress
  signature, only a read carries the epoch it was observed in. A new epoch opens only when a
  world-changing action settles with an outcome this run had not seen (type, arguments, status,
  references, content), and at a pause, an ask or a new drive; never for a skip or a refusal, a
  fixed-L0 action, or a command that reports `workspace_changed: "listed"` with nothing changed,
  deleted or changed directly. A read repeated after a real change is progress; a write, edit,
  command, refused action or note repeated with the same outcome never is, so such loops pause
  within four actions (`repeated_action` or `no_progress`) and a resume of a stalled run is
  ended again by the stall rule, not by the engine ceiling. A loop whose outcome differs every
  time because it changes the workspace (a write with a counter) is new each time and is not a
  stall: the run's budgets bound it; a command that prints the time on an unchanged workspace
  runs each time and is a repeat (above), so it stalls too. `record_note` keeps a note
  identical to an existing one only once and answers with the existing note's reference.
- **One reflection turn before a stall pauses.** Before a `no_progress` or `repeated_action`
  pause, the decider gets one reflection turn: `DecisionContext.reflection` (also on the HTTP
  wire) names the stall, the native strategy's request (purpose `reflect`) says what stalled and
  asks it to finish if the objective is met, take a different action or ask a member, and the
  decision is recorded with `reflection`. A decision whose actions all already ran under the
  same progress signature is not run unless fresh host fingerprints show an outside change:
  its actions are skipped (`agent.step.skipped`, `reason_code: "repeated_action"`, left out of
  the progress signature; the decision records `repeated: true`), before the reflection and at
  the pause alike, so a resume never runs them. If the reflection decision changes nothing (an
  unchanged signature again, or only actions that already ran in the run, a revert included),
  the run pauses unless fresh host evidence shows an outside change. One reflection per stall,
  counted as a decision and a model call; the engine
  restores it from the decision log on resume, including a reflection owed when the drive
  stopped. A resume of a stalled run gets no new allowance: a stall of writes, edits or
  commands that had its reflection pauses again (`no_progress`) before the decider is asked,
  unless guidance was given or the host detected an outside workspace change; a drive is a new
  epoch for reads only, so a read stall gets one new
  reflection per resume, as a new stall. A stall now costs at most one more model call than
  before.
- **Unknown outcomes a member can settle.** `slimx-agent pending` lists an action left
  `running`; `slimx-agent resolve STEP --happened | --did-not-happen` settles it (completed or
  failed, with a step event), recorded as **`agent.outcome.resolved`** with who decided (the
  member's word, not a verification). A
  replay-safe L0 read left unknown is retried once per drive (it runs again on every resume);
  other replay-safe actions keep the once-per-action rule. When the person interrupts the
  process while a command runs, the package calls the runner's `interrupt()` (when it has one)
  and sets its `interrupted`; a runner with `interrupted` set (the example runner ends the
  command's process group and settles its step as failed) makes the reference host stop the
  drive once that step is recorded (the host's `check_lease`); the CLI exits 3 on Ctrl-C. The
  reference host records every interrupt on the run (`agent.run.paused`, `reason_code:
  "interrupted"`, `objective.PAUSE_INTERRUPTED`, with `running_action_ids` for an action left
  in progress), during a command or outside one. Outside a command nothing else is told: an
  action under way is left in progress (an unknown outcome a member settles), and a model call
  under way is abandoned, not cancelled, and not counted.
- **One supported, recorded way to change a mandate.** `slimx-agent run --resume` refuses
  `--scope`, `--protect`, `--allow-command`, every budget flag and a different `--check`,
  naming `revise`; it keeps the stored grants (no command grant is added or dropped by
  `--runner`). Budget changes are recorded as **`agent.budget.revised`** with
  old and new values (budgets are outside the mandate digest); `agent.mandate.revised` is for
  authority changes only. `EVENT_TYPES` has 37 entries. The journal is the record of a run's
  configuration: the reference host journals the whole of `run.json` (objective, mandate with
  budgets, check, model-call budget, host runner and the isolation it attested) as `config`,
  with its digest as `state_digest`, on `agent.run.created` (now emitted when a standalone run
  is created), `agent.run.resumed`, `agent.mandate.revised` and `agent.budget.revised`, and
  writes `run.json` (atomically) only after; a change a resume records is journaled before the
  resume itself. A resume, `revise` and `approve --allow-always` that find the stored copy
  (`run.json`) and the journal's last record different (a process stopped before writing the
  copy, or either file was changed outside `slimx-agent`) rewrite the copy from the journal and
  say so; a mismatch the journal cannot explain (a run journaled by an earlier version, which
  recorded only the digest) is refused, saying it was changed outside `slimx-agent`. This makes
  an edit of `run.json` alone evident and undone. It does not protect the state directory from
  a process running as the same user (any command on a runner that attests no isolation
  included), which can rewrite it: one appended journal line is enough to make the next resume
  restore a wider mandate. The runner, at least, must match what the person names with
  `--runner` at every resume (see the host runner, above); the mandate has no such protection,
  and only a runner whose isolation keeps commands away from the state directory closes this. A
  run whose journal records no digest yet is accepted (without any runner its `run.json` names)
  and recorded from then on.
- **Exact allowed commands.** An allowed-command entry starting with `=` (`exact_command`)
  admits exactly that invocation: those words, nothing appended, no added environment and the
  default working directory (`ResourceClaims.command_settings` carries `env NAME` and
  `cwd PATH` for `run_command`; `command_allowed(settings=)`); `apply` stays with the file
  scope. The reference mandate allows the finish check that way, so the agent can run what will
  verify its finish; `approve STEP --allow-always` adds a parked command's exact line, recorded
  as a member's mandate revision, and only for a command that waits because it is not an
  allowed command (`command_not_in_scope`). `run --help` and the README agree that `*` is
  refused unless the runner attests isolation.
- **Model calls with a deadline.** The reference host gives every call a hard total deadline
  (`DeadlineModel`: `call_seconds`, default 300, or what remains of the wall budget when less);
  past it the run pauses resumably naming the timeout, the call counts (`usage.json`
  `abandoned`), and the request is abandoned, not cancelled. While an abandoned call is still in
  flight, no other call goes through the same port in that process (`model_port_busy`, a
  resumable pause): a new process is the clean way to continue. `RecordingModel` records every
  attempt, refusals included. The `[slimx]` adapter no longer asks the client for transport
  retries (`retries=0`), so one port call is one provider request, and one transient
  connection error pauses the run (`decider_error`, resumable).
- **Budgets that hold.** A missing `usage.json` while the journal shows decisions stops a run
  under any model budget. A token budget needs both input and output counts; a call whose
  estimated input alone would exceed what remains is not made; the call that crosses a budget
  completes.
- **Requests that fit the model.** The native strategy assembles every request against one
  budget (the model's context less its output reserve) that counts the messages and the
  declared tool schemas, at `chars_per_token` characters per token with every character outside
  ASCII counted as a whole token (`render.weighted_size`; parts are granted in characters, and a
  request that weighs more is assembled again against a smaller budget, the mandatory parts
  alone at the latest). The mandatory parts come first (the rules, the reply format, the
  strategy's own actions, the objective, the mandate summary and the notes down to stated floors
  of 1,000, 3,000 and 200 characters, the closing lines, and one action counted at the size of
  the largest offered); when they alone do not fit, no request is made and the run pauses
  (`DeciderBudgetExhausted("context")`, `budget_exhausted`). The rest is granted in priority
  order from one remaining counter: guidance, the standing evidence, new observations, reads
  asked beside the last actions, the working set, more actions, the index of the others, notes,
  the log, the rest of the objective and summary, the actions not available now. The first request of a decision leaves an eighth of the budget for its
  later turns, and each later request is fitted to the whole budget (earlier turns dropped
  first; a cut of the newest one that leaves an observation block of the decision open closes
  it after the cut, and when not even that fits, no request is made). A property test checks
  generated inputs, CJK and accented text among them, against the budget.
- **Indexed actions can be called.** With native action calls, an action the model describes
  (`describe_action`), or names in a call that cannot be used, is declared as a tool on the
  following requests, the most recent first (at most six; older ones may be evicted, the one
  just described never), so a provider that accepts only declared tools can call it.
- **Text that cannot be written.** A lone surrogate in a proposed action's arguments is a reply
  problem (the repair turn, then the usual path), never a `decider_error`; `write_file` and
  `edit_file` refuse such text cleanly. `edit_file` keeps bytes that are not valid UTF-8
  exactly (`surrogateescape` round trip), so an edit never changes bytes outside its
  replacement; `read_file` and `search_files` show those bytes as U+FFFD.
- **Smaller fixes.** New files are `0o666 & ~umask`; a replace keeps the permission bits, never
  setuid, setgid or sticky. Terminal output escapes format characters (bidirectional overrides
  and isolates, zero-width characters, direction marks) and lone surrogates. `search_files`
  walks once with directory handles, reading only the files its glob selects. Without a native
  call, a reply is used only when it is exactly one JSON object or one fenced block (a block
  quoted inside prose is not a call). The exact-name rule refuses a spelling only when the
  filesystem resolves it to another existing entry. `run_objective(announce=)` gives the
  mandate summary the decider gets, one line per action, and the CLI prints it.
- **Delegation to external agent harnesses** (`slimx_agent.delegation`, core, standard library
  only; [`docs/delegation.md`](docs/delegation.md)). A provider-independent contract for
  delegating work to a harness that keeps its own loop and tools: `DelegationRequest`
  (objective, deliverables, workspace, context references, offered `HostCapability`s, the
  authority rendered from the mandate and its digest, `DelegationBudget`, an optional session to
  resume, an optional variant and output schema), events (started, progress, action, approval
  requested, usage, finished, failed, interrupted, and the runner's decision, guidance and budget
  records), and a `DelegationResult` whose `control` (`per_action` | `escalations_only` |
  `environment_only`) and `observation` (`per_action` | `final_only`) labels are truthful for
  the session that ran: never above the agent's static `AgentCapabilities`, and `per_action`
  control only when every observed action matches one of the runner's own decisions. Usage is
  marked `reported`, `estimated` or `unknown`, and unknown stays `None`. `ExternalAgent` /
  `DelegateSession` are the adapter seam (start with `decide`, `emit`, an explicit environment
  and capability `invoke`; guidance, interrupt, wait, close). `DelegatePolicy` decides each
  action with the engine's rules (`Mandate.write_verdict`, `command_allowed`, scope
  destinations, `level_gate`), confines reads to the workspace whatever the write scope, refuses
  non-canonical paths, paths through a symbolic link and anything unclassifiable, and turns an
  ask into a refusal the delegate can read unless the host supplies an asker.
  `run_delegation` / `start_delegation` snapshot the workspace, run the session, enforce the
  wall-clock budget (and reported token and cost budgets) by interrupting, compute the delta
  from the directory themselves and check it again: a change the policy would not have allowed
  fails the delegation (`policy_violation`) with the delta kept. Only an explicit environment
  allowlist reaches an adapter, and a credential-like name is refused in it; guidance an agent
  cannot take is recorded and refused, never dropped. The budget seam with a parent run:
  `effective_budget(budget, mandate, remaining=None)` caps the delegation's wall time, tokens,
  cost and actions (`DelegationBudget.max_actions`) by the mandate and by the parent's
  `RemainingBudget`, and refuses a remainder that is unknown or used up; the result's
  `consumed` (`Consumption`: usage with its basis, wall seconds measured by the runner, observed
  actions or `None`) is what the parent subtracts with `remaining_after`, where an unknown
  consumption makes the parent's remainder unknown rather than untouched. An action budget is
  enforced by refusing further actions where the agent asks first, otherwise by interrupting.
  No kernel behaviour changes.
- **Claude Code adapter** (`slimx_agent.adapters.claude_code`, new optional extra `claude`:
  `claude-agent-sdk>=0.2.189,<0.3`; never imported by the core). `ClaudeCodeAgent` drives the
  SDK's long-lived client (guidance, interrupt, resume with a `state_dir`). Every tool call
  passes a `PreToolUse` hook (all tools, `on_failure="block"`) that classifies it onto the
  contract and asks the host, failing closed; changed input runs only after a second, unchanged
  allow; `can_use_tool` is the second line; `PostToolUse`/`PostToolUseFailure` report actions.
  Host capabilities are offered through an in-process MCP server. SDK messages map onto events
  (init → started, text → progress, result → usage from `model_usage` with cost marked
  estimated, finished / typed failure / interrupted). Server-side tool calls and calls that never
  reached a hook are reported as undecided, which withdraws `per_action`. The CLI runs through a
  private `env -i` launcher with named variables only (the SDK merges `env` over the whole parent
  environment), `setting_sources=[]`, a private `HOME`/`TMPDIR`/`CLAUDE_CONFIG_DIR` outside the
  workspace, auto memory off, non-essential traffic off and the CLI's credential scrub for its
  tools on; the adapter reads no credential. Tests use a scripted double built from the SDK's own
  types; an opt-in live test (`SLIMX_LIVE_CLAUDE=1`) and `examples/delegate_claude_code.py` are
  the only places the CLI starts. The default development install does not download the SDK
  (its wheel bundles the CLI, about 170 MB): there the adapter's tests skip and
  `scripts/check_coverage.py` leaves the adapter out of the total. A new extra `claude-test`
  pins `claude-agent-sdk==0.2.189`, and a third CI job (Python 3.12) installs
  `.[dev,service,claude-test]`, runs mypy against the SDK's real types and the adapter's tests,
  and enforces the adapter's floor (`check_coverage.py --extra claude`) and the `[claude]`
  install (`verify_distribution.py --extra claude`). The main jobs' distribution check still
  proves that a core-only install refuses the adapter by naming the extra, and that the SDK stays
  behind the `claude` extra. The import-tier guard reads module sources without importing them,
  so it checks the adapter everywhere.
- **Delegation hardening after an independent security review.**
  - The policy refuses a relative path (`relative_path`): the harness resolves it against a
    current directory that moves. `Glob`/`Grep` without a `path` are asked about, and run, pinned
    to the workspace through changed input; a glob that can climb (`..`, also inside braces) is
    refused.
  - `url_destination` names a URL's destination only when every parser reads it the same way;
    `WebFetch` uses it (`https://evil.example\@docs.python.org/` no longer passes as
    `docs.python.org`, nor numeric IPv4 forms, userinfo, percent-encoding, punycode, a trailing
    dot or a non-lower-case scheme).
  - Every tool the Claude Code classifier maps accepts only its known arguments
    (`KNOWN_ARGUMENTS`, read from the bundled CLI's schemas where possible); Agent's `isolation`
    and `cwd`, Bash's `dangerouslyDisableSandbox: true` and any unknown argument are refused;
    `Monitor` and `PowerShell` are no longer mapped; `StructuredOutput` must fit the requested
    output schema.
  - `ActionDecision` is strictly typed (`allowed` must be a real boolean), and the policy and the
    adapter re-check it.
  - The adapter requires Claude Code 2.1.248 or later (verbatim prompts): the bundled CLI's
    recorded version before start, the reported version when the session starts.
  - The workspace inspection is iterative and capped (`SnapshotLimits`: depth, entries, bytes)
    and never raises: an entry it cannot inspect is an `error` state the delta check flags
    (`uninspectable`); past a cap the result is `failed` (`inspection_incomplete`) with what was
    inspected kept, and a pre-run inspection that cannot see everything refuses to start
    (`snapshot_limits=` on `start_delegation` / `run_delegation`; `inspect_workspace`).
  - A final token or cost figure over its limit is recorded (`DelegationResult.over_budget`, a
    budget event naming its basis) and fails a session that otherwise completed
    (`over_budget`): cost reported only at the end is checked after the fact.
  - The Claude Code session reports guidance it never confirmed taking in as undelivered (a
    result that names no message proves nothing), and before its result kills what it left
    running (the CLI runs in its own session with a per-session marker;
    `reap_session_processes`).
  - The tools' environment takes exact names only; a variable that changes how programs load or
    start, where traffic goes, which certificates are trusted or how a harness behaves is
    refused unless the host also names it in `unsafe_env` (`unsafe_variable`); a proxy or
    base-URL variable, and each of an agent's new `AgentCapabilities.model_endpoints`, must
    point at a destination the mandate authorizes.
  - Claude Code: `credential_variables` may name only `ANTHROPIC_API_KEY`,
    `CLAUDE_CODE_OAUTH_TOKEN` and `ANTHROPIC_AUTH_TOKEN`; host variables named `ANTHROPIC_*` or
    `CLAUDE*` are refused; a gateway is the new `base_url=` (a model endpoint the mandate must
    authorize). With the credential scrub on (the default), the adapter refuses to start on
    Linux without `bwrap`, which Claude Code needs for it.
  - Claude Code state: one session at a time per state directory (a lock); a fresh `home` and
    `tmp` per session; the launcher created exclusively (`O_EXCL | O_NOFOLLOW`) under a random
    name; a symbolic-link or another user's state path refused; `resume` continues only a session
    recorded in that state directory for the same workspace and mandate (see the second round
    below for what identifies the workspace).
  - Documentation corrected: `env -i` does not keep secrets from commands (a same-user process
    reads `/proc/<pid>/environ` of the calling host process), with the deployment rule that
    follows; what the credential scrub really does (bubblewrap) and what only a live run shows;
    and the limits that remain recorded in `docs/delegation.md`.
  - Second review round. Resume is bound to a nonce minted at a session's first start (kept in
    the state directory's record) and to the request's new `workspace_identity`: a result
    carries `resume_token` (`<session>:<nonce>`) and `resume=` takes only that token, since a
    directory recreated at the same path can have the same device and inode (now only a sanity
    check). Usage counted before a session ended without a final figure has the new
    `lower_bound` basis, which `remaining_after` treats as unknown. The mandate's `max_actions`
    caps `DelegationBudget.max_actions` (each tool call is one action).
  - Claude Code: removing a session's directory never follows a link swapped in on the way
    (descriptor-relative removal); the reaper kills only processes that carry the marker and
    descend from the launcher (whose process id the launcher records), checks each again before
    the signal (through a pidfd where Python has one) and reaps what it killed when the host is
    PID 1; a glob brace alternative that is absolute or starts with `~` is refused; boolean
    arguments must be real booleans (`dangerouslyDisableSandbox: 0` is refused). The docs say
    that the WebFetch rule judges only the URL a call names (same-host redirects are the
    harness's), how an older custom CLI can still expand an `@path` in the first prompt, and
    that a changed meaning of an existing argument cannot be detected.
  - A live probe: `examples/delegate_claude_code.py ROOT --probe` (`examples/claude_code_probe.py`,
    also run by the opt-in live test) answers with evidence the fourteen points only a live run
    can establish (hooks before every call, changed input, decision timeouts, unknown
    arguments, verbatim prompts, guidance, the scrub's sandbox and the `/proc` rule, the marker
    and the reaper, setting sources, server tools and per-model usage, the harness's budget
    stop, resume, WebFetch, Glob and Grep through a link), each `observed`, `not_observed` or
    `could_not_test`, about 20 to 30 model turns under a planned cost ceiling (below). Its
    verdicts are tested on synthetic evidence and its run against the scripted fake agent.
  - Third review round. Claude Code cost is the larger of the per-model `costUSD` sum and
    `total_cost_usd`; a model without a `costUSD` (one the CLI does not price) makes it a
    `lower_bound`, or unknown, never a zero, and tokens summed from the stream (no
    `model_usage`) are a `lower_bound`. A new `DelegationResult.unenforced_budgets` names a
    token or cost limit the final usage could not be checked against (the parent's remainder
    for it becomes unknown). The docs say a cost budget binds only for models the CLI prices,
    that a host delegating real work sets `max_actions`, where the reaper checks and then kills
    by pid (on a Python built without pidfds), that a `did_not_stop` session's
    processes are unbounded until its thread ends, what the resume binding does not protect
    against, and that with the scrub off a `setsid nohup cmd &` now survives with its marker.
  - The probe as an instrument: point 7 counts the credential names a command sees (its own
    environment and every process's through `/proc`, names and counts only) with the scrub on
    and off; points 5 and 9 rest on the kept transcript and Claude Code config and on the hook
    inputs, not on the model repeating text; point 1's "a denied call did not run" rests on the
    denied write's file not existing; point 4 cannot judge a call that reached no hook. The cost
    is a planned ceiling (`--max-cost`, now default 1.50; `--turn-cost` reserves one turn per
    session, default 0.10): a session starts only when it fits, an unknown or lower-bound cost
    is charged its whole share, and the worst case is stated (`max-cost + 5 x` the excess of the
    largest turn over `--turn-cost`, one per session). Before the layout is removed, and when
    `--keep` keeps it, it is scanned for the credential (by hash, and its last 20 characters)
    and the host canary; a hit fails the probe and is reported by file name only, the printed
    JSON withholds both values, and the live test no longer keeps the layout.
  - With the native strategy and the reference host: the package still executes no command. The
    delegation contract starts nothing; the Claude Code adapter passes the package's execution
    scan without an exemption, and `AGENTS.md` now says what an external-agent adapter may do (start
    its agent's own harness through the agent's official SDK, and signal processes of the
    harness it started) and what it must report. A delegate's command honours exact command
    entries (`=pytest -q`). The probe type-checks with or without the SDK (`mypy` now covers
    `examples/`). The docs say to run a delegate only in an environment you are willing to give
    that agent, and why the delegation keeps its own usage, budget and event types beside the
    engine's.
  - Fourth review round, on the pull request. Claude Code writes a numeric `costUSD` for every
    model, `0` for one it does not price, and its result does not say that it could not price
    it: the adapter now treats a model with tokens and a zero (or missing) cost as unpriced, and
    every cost behind a custom `base_url` (a gateway) as a `lower_bound`, so the cost budget is
    named in `unenforced_budgets` and the parent's cost remainder becomes unknown; a result whose
    models are all priced stays `estimated`. The harness's `SHELL` is looked up on the fixed
    `/usr/bin:/bin`. The docs say that a cost budget binds only where the CLI prices the model
    (the adapter infers an unpriced model from tokens without cost), that the reaper reads
    `/proc/<pid>/stat` and `/proc/<pid>/environ` of every process of the user (held in memory,
    never logged), and that Claude Code's `Bash` tool keeps its working directory across calls,
    so an earlier allowed `cd` moves where an exact (`=`) entry runs. The probe: point 7 needs a
    parsed line for every credential name the host holds in both outputs; point 12 is
    `could_not_test` when the attempt in another workspace did not run (that attempt never starts
    Claude Code now); points 5 and 9 rest on a positive control, one turn with project settings
    loaded, `@path` expansion on and no tool, whose transcript must show its own `CLAUDE.md` and
    `@path` file. So the probe runs up to five sessions.
  - Review of the pull request's first head. A session that ends between two of the runner's
    checks can no longer slip past a limit: when its work ended (below), or the runner gave up
    on it (a session that raised, or did not stop), every limit already passed (the wall clock
    beyond `max_wall_seconds`, or a token, cost or action count reported beyond its maximum) is
    recorded as a `budget_exhausted` event and named in `over_budget`, which now also names
    `wall_seconds` and `actions`; a session that otherwise completed is `failed`
    (`over_budget`). Limits are inclusive, and the workspace is still inspected and its delta
    judged. Claude Code: a `resume_token` is handed out only once the session's record exists
    in the state directory; otherwise the new `DelegationResult.resume_unavailable` (and a
    `progress` event) says why, never with the path. An executed call the adapter could not
    report lowers `observation` to `final_only`, and a reaper that fails is reported as a
    `progress` event.
  - Security review of the pull request. The limits are judged at the end of the session's
    work, its latest terminal event (`finished`, `failed`, `interrupted`) as the runner
    timestamped it (without one, when its result arrived or the runner gave up), not after the
    adapter's clean-up, and `consumed.wall_seconds` is that same span: a session whose harness
    finished inside its wall limit is no longer failed because disconnecting and ending its
    leftover processes took longer. A wall-clock stop after the work ended is no budget stop (a
    session that never hands back its result is still given up as `did_not_stop`). A session
    stopped at a limit names it in `over_budget` too. Claude Code: the resume token is handed
    out only if the session's record, read back when the session ends, still holds; a record
    removed or changed during the session means no token and says so. The probe: the
    control's `CLAUDE.md` is inert, only transcript entries the model did not write count, and
    a ROOT with project instructions in it or above it is refused. The docs say that any
    `base_url`, even the default endpoint's, leaves a cost budget unenforced.
  - The runner no longer trusts an adapter to order its calls (review of the pull request's
    third head). `invoke` runs a host capability only for a call the runner itself approved,
    with the same arguments, once, and not after a budget stop or the session's end; a call
    without an approval is refused and recorded with the new reason code `adapter_contract`
    (one after a stop as `delegation_stopped`), and the result then claims no `per_action`
    control. An action id names what was approved under it: the same action asked about again
    before it ran, or the confirmation of a changed input, is one action; anything else under
    that id, or the same action after it ran, is a new action, judged and counted. An `action`
    event is decided only if it matches an approval under its id (kind and tool, one event per
    approval). `decision` and `budget_exhausted` records from the adapter are dropped and
    recorded as `adapter_contract`. A post-run inspection that meets an entry it cannot inspect
    is incomplete (`inspection_incomplete`), and deletions under that entry are not reported.
    `consumed.wall_seconds` is never clamped: a negative span can only come from a broken
    runner, and `Consumption` refuses it.
  - Security review of the pull request's fifth head. Once the session is stopped (the runner's
    budget stop, a token, cost or action count past its limit, the wall clock past its limit,
    or the session's own terminal event), every further decision is refused as
    `delegation_stopped`, as host capability calls already were. The end of the session's work
    is the later of its terminal event and its last decision, approval request, action or usage
    event, so work an adapter reports after saying it finished is on the clock (the adapter's
    own clean-up still is not). Arguments are compared in a canonical form that equates only
    what a JSON round trip may change (an integral float and its integer, `1.0` and `1`), not
    `true` and `1` or a string and a number; a value that is not plain JSON matches nothing
    (an action claiming one is refused as `invalid_arguments`). The probe also refuses a ROOT
    with a `.claude/rules` directory in it or above it. The docs list more of what the runner
    takes on the adapter's word (that the harness obeys a refusal, gets only the allowlisted
    environment and stops when asked; the result's status, summary and structured output) and
    two things only a live run shows (whether the CLI sends a host capability exactly the
    allowed input; whether it reports a hook-denied call as a failure).
  - Asks at the same time, and unreadable files (review of the pull request's fifth head). Each
    decision is committed under one lock with everything it depends on, checked again there:
    the stop, the action budget, the approvals by id and the host capability approvals. Two
    asks at once can no longer both take the last action, nor one action asked twice at once
    count twice, and a person's approval of a file is recorded for the delta check only when
    its decision is committed as allowed (`DelegatePolicy.judge` decides without recording;
    `record_approval` records; `decide` still does both). `DelegationRun.wait` may be called
    from several threads, and from the host's `on_event`: events reach `on_event` once, in the
    log's order, outside every lock of the run, those recorded while the outcome settles after
    settlement. A file the inspection cannot read is now an inspection error (state `error`,
    `unreadable:<error>`), not a file state: in the baseline the delegation refuses to start,
    and after the run the inspection is incomplete and the file an `uninspectable` violation.
    Both messages name the entries (workspace-relative, each as a JSON string, the first five
    and then how many more).
  - The workspace root and the usage (review of the pull request's sixth head). The workspace's
    identity (the directory itself, by device and inode) is pinned before the run and must
    hold before the post-run walk, as the directory it lists, and after it: a root renamed away
    and recreated, or swapped for a link, is a violation of its own (`workspace_replaced`), the
    result is `failed`, and no delta is computed from the other tree. Every walk opens each
    directory without following a link and checks it is the one listed, and reads files and
    links through their directory's descriptor, so an entry swapped during the walk is an
    error, never followed. The settled usage is never below the greatest cumulative figure the
    agent reported: a lower final figure is replaced by it as a `lower_bound` and recorded as
    `adapter_contract`, as is a cumulative counter that goes down; budgets and `consumed` use
    the settled figures. `WorkspaceSnapshot` gains `root`, and `directory_identity` is new.
  - Security review of the pull request's seventh head. The walk is now relative to
    descriptors all the way down: the workspace is opened once and every other directory is
    reached from it one component at a time, each opened relative to its parent's descriptor
    without following a link and checked to be the one listed, so a directory on the way to
    another swapped for a link while the walk runs is an error at that directory, never
    followed (subdirectories were opened by full path, which no-follow guarded only at the last
    component). The later held-ancestor walk below supersedes its descriptor bound. A
    result that carries no usage settles the figures reported during the run as lower bounds,
    whatever their own basis (no breach). The docs record that `on_event` may get the last
    settlement events after `wait()` returns (the outcome's own log is complete), and the
    walk's limits: mounts inside the workspace are crossed, renaming the workspace's parent
    reads as `workspace_replaced`, and so would a file system whose directory inode numbers
    change; a harness whose cumulative counter resets loses `per_action` control.
  - What crosses into the runner is copied once, where it crosses (review of the pull request's
    seventh head). A host capability's arguments are copied as plain JSON before anything is
    checked, and the schema check, the approval's digest and the handler all get that copy, so
    an adapter changing the mapping it passed (from another thread) can no longer make an
    approved call run with other, or schema-invalid, arguments. An ask is copied before it is
    judged: what is judged, digested, counted and recorded is the copy, and the policy and the
    host's asker get one of their own. A changed input is copied once and handed on as decided;
    the asker's decision is made again from one read of each field. Events are recorded as new
    events of their exact class (text and numbers as built-in types, invalid text as a marker,
    a usage made again, a structured output copied), and so are the result's usage,
    error and structured output: a structured output that is not plain JSON is dropped and
    recorded as `adapter_contract`. The adapter is handed copies of the host capabilities'
    schemas and of `output_schema`, which must be plain JSON. Arguments, paths or destinations
    that are not plain JSON (or not a mapping, or not a list) are refused instead of raising.
  - Copies count every visit to shared nested values within one million parts, 100 levels and
    4096 bits per integer. Text and exception logging never formats arbitrary adapter values;
    invalid text is `[not text]` and a contract breach. The workspace walk holds ancestors open,
    opens each directory once and rejects a replaced parent on exit, discarding its subtree;
    its descriptor bound is now `max_depth + 2`, with no claim to an atomic snapshot.
  - An adapter's early result cannot settle an admitted host handler. Admission closes before
    draining handlers; final inspection and wall-time accounting include their completion.
    Handler callbacks are delivered after they return. Direct handler self-wait and synchronous
    event-callback waits before settlement are refused; settled-outcome reentry remains valid.
    The host owns callback cancellation/deadlines; the runner cannot terminate a stuck callback.
  - Final inspection checks the opened root identity before reading descendants, opens raw
    path components without following links, bounds directory enumeration before sorting and
    counts actual file bytes rather than a stale listed size. Overflow reads at most one extra
    entry or byte and makes the inspection incomplete.

### Changed

- The policy tables are gone: the family tuples, `policies._TIER_BY_TYPE`, `_GRANT_BY_TYPE`,
  `CAPABILITY_BY_TYPE` and `PREAPPROVABLE_STEP_TYPES` are views of `BUILTIN_ACTIONS`' legacy
  plan fields. `ALLOWED_STEP_TYPES` is the plan vocabulary, unchanged (41 names);
  `ACTION_TYPES` adds the objective-only `run_command`.
- `requires_stop` is a view of the one effect-level predicate (`mandate.level_gate`) over the
  legacy tiers. `manual` and `review_checkpoints` admit L0 and honor review marks, `auto_complete`
  admits up to L2, with identical answers for every 0.21.0 policy.
- The contract no longer says code execution is "deliberately NOT provided": execution is an
  action whose effect class the mandate governs and whose isolation the host must attest.

### Removed

- **`/internal/run-check`** and its shared-workspace runner. It executed in a mutable directory
  beside the service token and could never back an exact-snapshot result. Starting the service
  while `SLIMX_AGENT_ENABLE_RUN_CHECK` is set to any value now fails with an explanation.
  *Migration:* remove the variable and the workspace mount from the service; run commands
  through a host-side isolated runner as the `run_check` / `run_command` handler.

### Host migration (plan mode only, no behavior change)

- Re-pin. `ALLOWED_STEP_TYPES` is unchanged; `EVENT_TYPES` has 37 entries; `APPROVAL_POLICIES`
  has `every_action` (refuse it at the host route until the product offers it).
- `run_command` is objective-only: plans, `validate_plan` and `repair_plan_data` treat it exactly
  as 0.21.0 did (not a step type), and a plan step of that type fails as unsupported even when a
  host registers a handler for it.
- Every callback now carries `X-SlimX-Agent-Protocol: 2`. **A host must serve an objective run
  only to callbacks carrying it**: a 0.21.0 engine ignores `drive_mode` and would drive the run
  as a plan, without the mandate.

### Host adoption (objective mode)

- **The host must state scope and protected paths; omission asks for everything.** A mandate
  without `scope`, or with empty `file_globs` / `allowed_commands` / `destinations`, admits no
  write, command or destination automatically. To let a run change the whole working copy, send
  `file_globs: ["**"]` together with the protected paths (checks, tests and their
  configuration).
- The host's runner contract owns `run_command`'s environment policy: it refuses credential and
  loader names. The engine derives the effect class and keeps no denylist.
- A handler that cannot know whether its effect happened (a timeout after sending, a lost
  response) must raise `StepOutcomeUnknown`, not `StepExecutionError`: a declared failure is an
  observation the decider may answer by repeating the action.
- An `outcome_unknown` pause names the step. The host resolves it from its own records by moving
  the step to a terminal state, or back to `pending` under a new generation; until then every
  drive pauses again without dispatching it.
- A `host_error` pause names the failing callback; the host repairs it and executes again.
- **Indirect writes: the host MUST execute exactly what it admitted.** The engine binds the
  claims it resolved once per dispatch into the admitted action digest but cannot see what the
  handler applies; the host freezes the staged content at admission and refuses to run content
  that differs, or it can apply files the mandate never admitted.
- **Paths are matched literally.** Matching is case-sensitive and exact to the code point: a
  host on a case-insensitive or Unicode-normalizing filesystem canonicalizes (case, NFC/NFD)
  before it claims a path. `*`, `?`, `[`, `~`, a leading `-` and `:(...)` are legal in a
  canonical path, so handlers use no shell and no git pathspec magic and pass `--` before
  paths. Reads are not path-checked, and bidirectional-control and zero-width characters are
  not refused. A pattern that starts with a glob protects every tree claim (a staged directory
  could hold a match), never an unrelated file. Mark the paths a `/claims` answer resolves as
  `files` or `trees`: kind-less `writes` are read as trees.
- An action superseded by guidance stays closed: a host must not re-open it by writing a status
  on it (the engine refuses it with `superseded`; a replay-safe one rewritten to `running`
  reaches `retry` once first, and is never dispatched). A `prepared: true` skip leaves a
  prepared effect for the host to discard; `prepared: null` means the host's own records must
  tell. Tree scope admits the directory itself under `dir/**`.

## 0.21.0 — tagged `v0.21.0` (no published artifact)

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
