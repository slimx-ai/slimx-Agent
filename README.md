# SlimX-Agent

The portable agent core of the SlimX platform:

- the **action descriptors**, grant, policy, and event **contracts**;
- **mandates** and the effect-level policy (auto / ask / refuse) behind the permission and
  approval gates;
- a typed **execution engine** with one drive loop for **plan runs** (the next planned step) and
  **objective runs** (a decider proposes actions under a mandate);
- a **native strategy** (`slimx_agent.native`) that decides objective runs with any model
  through a small model port, and **capability packs** (workspace, command, notes);
- a **reference host** and the `slimx-agent` command line, to run an objective on a directory
  without a host application;
- the **planner**: plan schema, prompt, checks and repairs ([docs/planner.md](docs/planner.md));
- the **context policy** (`slimx_agent.context`), below;
- a provider-independent **delegation** contract for external agent harnesses, with truthful
  control and observation labels;
- an optional **standalone service** that runs the same engine in its own container.

| Layer | Repository | Job |
| --- | --- | --- |
| Model execution | `slimx` | providers, payloads, retries, structured output, parallel fan-out |
| Knowledge / retrieval | `SlimX-RAG` | ingest, chunk, embed, index, retrieve, cite |
| Connector transport | `SlimX-MCP` | SSRF-guarded, capped MCP transport |
| **Agent core** | **`SlimX-Agent`** | **contracts, policies, typed engine, planner, standalone service** |
| Reasoning workspace | `slimx-CR` (SlimX-AI ControlRoom) | UI, persistence, authorization, capabilities, host orchestration |

## Current adoption

SlimX-AI ControlRoom consumes this package directly, pinned to an exact source commit (its
compatibility matrix names the commit):

- `contracts`, `tools`, and `policies` — ControlRoom's modules of the same names are thin
  re-exports of these objects (identity, not copies).
- `engine` — ControlRoom's executor drives every in-process run through
  `engine.execute_run_events`, over its SQL `RunStore` and its governed `HOST_TOOLS` registry.
- `service` — ControlRoom's optional standalone container is built from this repository and
  runs the same engine against the host's `/internal/agent-host/*` callback API.

These stay with the host by design:

- persistence and its SQL store;
- authorization and workspace scope;
- provider-profile resolution and egress policy;
- every tool handler;
- approval receipts and the invocation ledger;
- the actor-aware root-launch service;
- planning calls: what is offered and ready, sends, retries, storage, history and review.

**Host obligation for indirect writes.** For an action whose claims the host declares (such as
`apply_patch_sandbox`), the engine resolves the claims once per dispatch and binds them into the
action digest it admits. The engine cannot see what the handler then applies, so the host MUST
execute exactly what it admitted: freeze the staged content at admission, and refuse to run (an
unknown outcome or a declared failure, never a silent substitute) when it differs from what was
admitted. Otherwise a host whose staged writes change between admission and the handler can
apply files the mandate never admitted, including protected ones.

**Planning ownership.** `slimx_agent.planner` owns the plan rules, prompt, reply schema, checks and
repairs behind one versioned request. The host decides what is offered and ready, sends the prompt
and stores the result. There is no default step limit: a limit on what a model may write is the
caller's explicit choice. See [the planner](docs/planner.md).

**Context ownership.** `slimx_agent.context` decides, without a model call, which version a request
is about and whether the change is clear (`resolve`), and which sources fit one call (`assemble`,
`select_context`). What it cannot read or place it asks about; it never edits on a guess and never
substitutes another version. The host lists the sources a member may use and counts the real
request (`fits`). Every `assemble` asks the host again, so a revoked source, and anything
remembered from it, stays out of the next call. Resolving grants nothing: writes, spending and
dispatch stay with the host and its mandate. The reader recognizes a limited set of explicit
English, Arabic and German forms. A caller that knows the operation can supply it. An answer-only
caller stays read-only. A reply is bound to the exact question, request and selected versions.

For a selected page and “Make it bigger.” the change question has these outcomes.

| Reply | Decision | Version use |
| --- | --- | --- |
| Answer option, “No, only explain it.” or “لا تعدّل، فقط اشرح” | Answer | Evidence |
| “Enlarge the title font.” | Edit | Working copy |
| A change option with “No, only explain it.” or an unclear reply | Ask again | Evidence |

The original words stay in the request. Quoted examples confer no permission. A prohibition on
the change takes precedence, while a separate restriction such as leaving the footer alone stays
with an affirmative title change. For example, with Snake selected, adding "Do not edit Snake"
or "No changes allowed" keeps the version read-only. Excluding a different version never selects
it for editing. The reader checks each named version in an exclusion such as “Do not edit
Pong or Snake.” A selected or displayed version cannot override a correction to a target
answer. A pending correction in memory can only prompt a fresh choice on the same request,
including after a reload or version change. The host still checks access at use.

## Follow one report from proposal to verification

Run `python -m examples.evidence_report` from a checkout. The
[offline example](examples/evidence_report.py) uses a scripted model, a temporary
workspace and a host-owned check. It makes no provider or network calls.

1. Review the proposed total. When repair removes its only source, the host withholds approval.
2. Run the corrected proposal. A failed read blocks its dependent report. Independent notes
   still succeed. The host rejects a finish with an unresolved condition.
3. Restore the input and resume the same journal. The report now passes the current check
   and the example prints `Verified report 43`. A saved file alone would not meet this test.

Use [proposal review](docs/planner.md#reviewing-repairs-before-approval) before approving
a plan. Keep the accepted condition, source versions, checker identity and current bytes
together. A model acknowledgement can remove a repeated observation from the next prompt.
It cannot erase a failed host check. Reuse a verdict only for the same claim and inputs.
See the [dependency and recovery contract](docs/service-contract.md#objective-mode-protocol-2).

### Size, scope and spending

| Boundary | What the host can rely on |
| --- | --- |
| Reply space | `minimum_reply_tokens(mode)` can measure a complete minimal reply. `request_fits` checks the assembled request and its output reservation. The engine can shrink a preferred allowance within the model ceiling. An impossible request stops before a send. |
| Action batches | Preserve the complete ordered membership and dependency edges. Reject malformed or incomplete records. Independent rows may run when a prerequisite fails elsewhere. |
| Reads and searches | Use `start_line` or the returned `continuation` to read more, even inside a line. Each request reopens and checks the file. A stale continuation fails. A partial page has no whole-file digest. A search can skip an oversized or inaccessible file or omit hits. Treat partial zero matches as inconclusive. |
| Ordinary reference run | Actions, calls, decisions and reported usage accumulate across resumes. The wall clock restarts with each execution. Ordinary token and cost thresholds can be crossed by the last call. |
| Strict programmatic run | Pass the same `StrictBudget` to `run_objective` on creation and resume. Use a private POSIX ledger outside the workspace. Its `reserve_for(request)` must bound the entire chargeable attempt and each attempt must pass through the port. Share that ledger across related runs. Unknown charges stay reserved until the host reconciles them using the durable attempt ID. |

The [reference ledger](slimx_agent/reference/reservations.py) exposes `snapshot()` and
`reconcile(attempt_id, usage)`. An estimate that can understate actual usage or an adapter
that retries privately cannot enforce a strict ceiling. The [tests](tests/test_strict_budget.py)
cover interrupted calls and repeated reconciliation.

## One engine, two placements

- **In-process:** the host calls `engine.execute_run_events(store, registry, run, profile=...)`
  with its own store, registry, and profile type.
- **Standalone.** `slimx_agent.service` drives the same loop using lease-fenced host callbacks.
  The host keeps database and provider credentials. See [service authentication](docs/service-contract.md#auth)
  for the shared internal token and local compatibility mode.

## Run an objective without a host application

The reference host drives an objective on one directory with the native strategy, the
workspace and notes packs, and (only when you supply a runner) commands:

```bash
pip install -e '.[slimx]'            # the model adapter; slimx reads the provider's own key
export OPENAI_API_KEY=...            # or the variable your provider uses
slimx-agent run --workspace ./demo --provider openai --model <model> \
    --objective "Fix the greeting in greet.py."
```

**SlimX-Agent decides, governs and records commands; a host runs them.** The package executes
no command (a test scans its source as a guard against reintroducing a runner by accident, not
a proof: it rejects direct imports of the modules that start processes and direct uses of the
`os` functions that do). Standalone use with commands needs a runner you supply:
`--runner MODULE_OR_PATH:CALLABLE` names a callable that takes the workspace root and returns a
`CommandRunner`. It must come from outside the workspace: a file there, or a module or package
the import system would load from there (through the current directory, for example), is
refused before any of it runs. The package takes a runner's attestation (`isolated`) on its
word: choosing a trustworthy runner is yours. The repository's
`examples/local_runner.py` is such a runner for **disposable environments only** (a throwaway
container): it runs commands on that machine, as that user, with no isolation, and it is not
part of the installed package. Inside such a container:

```bash
slimx-agent run --workspace ./demo --provider openai --model <model> \
    --objective "Make the unit tests pass without changing them." \
    --runner examples/local_runner.py:make_runner --check "python -m unittest -q"
```

- **The mandate.** It prints the mandate it works under, generated from the mandate itself.
  By default every file in the workspace may change without asking (`--scope` narrows that),
  and these are protected, in any letter case: `.git`, `.githooks`, `.husky`, `.envrc`,
  `.env*`, `.vscode`, `.idea`, `.github/workflows` and `.gitlab-ci.yml` (what runs on your next
  ordinary action, or carries credentials), plus anything given with `--protect`. **Tests are
  not protected by default**: add `--protect 'tests/**'` when the run must not change them.
  Budgets bound the run (`--max-actions`, `--max-decisions`, `--max-seconds` per execution,
  `--max-model-calls`, `--max-tokens`). A write outside the scope or to a protected path is
  asked of a member: the run stops (`awaiting_approval`) with the action parked and nothing
  written.
- **Commands are off by default.** Without `--runner` no command runs, `--allow-command` and
  `--check` are refused, and `run_command` is not offered. With a runner, the mandate governs
  every command: it needs `--allow-command PREFIX` (`=` before it allows that exact invocation
  only: those words, no added environment, from the workspace root) or a `--check`; the files a
  command changes are kept only with `apply: true` and only where the mandate's file rule allows
  (the runner asks it); `'*'` (any command) is refused unless the runner attests isolation. The
  runner states what it attests: one that attests no isolation (the example) is labelled "(no
  isolation)" in the mandate summary and the action menu, and its commands are never replayed.
  The runner is the run's: it is stored with the run, and a resume must name it again with
  `--runner`, resolving to the same file or module (compared by identity, not spelling: the
  file each one resolves to now, whatever its content is now), so the code the CLI runs always
  comes from what you typed; anything else is refused, naming the stored reference (it comes
  from the run's record, so check it before you name it) and `revise --runner`, which records a
  change. What it attests is recorded
  when the run starts and at every resume; a runner that attested no isolation when the run
  started cannot claim isolation later unless a member revised the run. Whatever the runner, the
  package checks the shape of what it returns (a result of the wrong type is a host fault),
  clips the output, waits for it no longer than the command's wall limit plus 30 s (or what
  remains of the wall budget), after which the outcome is unknown and the run pauses resumably,
  and checks every change it reports against the mandate: a change the mandate refuses, kept or
  made directly in the workspace, or changes kept without `apply`, fail the step as a host
  fault and pause the run (`host_error`).
  The command line makes itself non-dumpable before it loads a runner, so a command the runner
  starts cannot read the CLI's environment (your provider key) through `/proc`. Ctrl-C ends the
  run resumably (exit 3) and records the pause on the run (`agent.run.paused`, reason
  `interrupted`, naming any action left in progress); the package asks a runner that can be
  asked (`interrupt()`) to stop, and the example runner then ends the running command's process
  group and settles its step as failed.
- **The finish check.** With `--check`, a finish is verified by having the runner run exactly
  that one command on the workspace as it is: the host queues its own `finish_check` action,
  the first finish on a new workspace state is deferred until it has run, and the run completes
  only when it passed. The agent may run the same check itself first: the mandate allows exactly
  that invocation (nothing appended, no added environment, from the workspace root). The check
  executes the workspace's tests, which the agent may have written: protect them when that
  matters. Without `--check` a finish is accepted on the model's word, and the outcome says so;
  `verified` is false and `verification` is null. For example, a saved report can have a failed
  total check. Its bytes remain available, the host defers completion and the JSON
  `verification.evidence` names the failed check step. A passing check covers only its
  accepted condition. Hosts with several conditions should evaluate each separately using
  [VerificationClaim and evaluate](slimx_agent/verification.py). A prior journal without a
  claim identity remains readable but cannot supply verification credit.
- **Stops are resumable.** The run is kept in a state directory (default under
  `$XDG_STATE_HOME/slimx-agent/`). It exits 0 when completed, 3 when paused or waiting for a
  member, 2 for a usage or setup error. `slimx-agent run --workspace ./demo --resume` (with the
  run's `--runner`, when it has one) continues from a fresh process under the mandate the run
  has: a flag that would change it (`--scope`, `--protect`, `--allow-command`, a budget, a
  different `--check`) is refused, naming `revise`, the one supported way to change a mandate,
  which the journal records. The journal is the
  record of the run's configuration (`run.json`: mandate, budgets, check, runner): the whole
  configuration and its digest are journaled when the run is created, at every resume and at
  every member revision, and `run.json` is written after, as its copy. A resume, `revise` and
  `approve --allow-always` that find the copy and the journal's last record different (a
  process stopped before writing the copy, or either file was changed outside `slimx-agent`)
  rewrite the copy from the journal and say so; a run journaled by an earlier version, which
  recorded only the digest, is refused instead. That makes an edit of `run.json` alone evident
  and undone; it does not protect the state directory from a process running as you, which can
  append to the journal too (see the known limits).
  An action's result counts as shown to the model only once a request carrying it got a reply:
  a result omitted by a stopped drive or a tight context stays owed until a request carries
  it, under the same budget rules as a new observation; an entry that cannot fit even alone
  in its available section is named and released.
  `slimx-agent guide --workspace ./demo "text"` posts guidance that the run takes at its next
  action boundary.
- **Budgets count over the whole run**, across resumes: actions, decisions, model calls
  (`--max-model-calls`) and tokens. Wall time (`--max-seconds`) is the exception: each
  execution starts its own clock, and it also bounds each model call. A pause prints what each
  budget has used; `revise` may raise one, recorded as `agent.budget.revised` with the old and
  new values (budgets are outside the mandate digest). Every model call has a hard total
  deadline (300 s, or what remains of the wall budget when less); past it the run pauses with a
  reason naming the timeout. The abandoned request is not cancelled (it may still complete, and
  be billed, at the provider); it counts as a model call, and while it is still in flight no
  other call goes through the same model port in that process (the run pauses with
  `model_port_busy`): continue in a new process. Transport retries are off, so one transient
  connection error ends the call and pauses the run (`decider_error`); a resume continues it.
  A token budget needs input and output
  token counts from the model (a model that reports neither, or only one, stops the run), a
  call whose estimated input alone would exceed what remains is not made, and the call that
  crosses the budget completes, so a run can end somewhat past it. If `usage.json` is deleted
  while the journal shows decisions, a run under any model budget stops rather than start
  counting from zero.
- **A member decides parked actions between drives.** `slimx-agent pending` lists what waits
  and why; `slimx-agent approve STEP` approves one, bound to the exact action and mandate it was
  asked under (if either changed, the run asks again); `approve STEP --allow-always` (a command)
  also adds exactly that command line to the mandate, so it does not park again;
  `slimx-agent deny STEP --reason TEXT` declines it, and the run sees the reason;
  `slimx-agent resolve STEP --happened | --did-not-happen` settles an action whose outcome is
  unknown (a process stopped while it ran), recorded with who decided: it records the member's
  word, not a verification (a read left that way is simply run again on resume);
  `approve STEP --allow-always` applies only to a command that waits because it is not an
  allowed command; `slimx-agent revise` adds or removes protected paths and allowed
  commands, replaces the scope, or raises a budget. Each is refused while a run is driving, and
  each is recorded on the journal, as are resumes (`agent.run.resumed`) and mandate changes
  (`agent.mandate.revised`, with the old and new digests), so the journal alone explains the
  run. An allowed command prefix also matches an argv whose arguments needed quoting
  (`python -m inventory.report --currency 'kr '`); a command line with real shell syntax still
  needs `'*'`, which only a runner that attests isolation can be given.
- **The working set.** Files the agent read stay in its context while the run's records show
  them unchanged. It follows what a command reports, not what its runner attests: the files a
  complete report names (changes it kept, changes it saw made directly) are dropped, a report
  that is not complete drops the named paths and keeps only other files the host still shows
  unchanged (without a view, it drops them all), and a complete report naming no change keeps
  them all. The example runner
  reports its changes that way, and says its report is not complete when its bounded snapshot
  cannot cover the workspace or applying changes fails. A partial apply lists the paths kept
  before failure, names those not kept, and retains the known paths in the run's evidence.
  A completed write or edit whose proposal checkpoint lost its path is a change of unknown
  extent: earlier command/check results become stale, and only files the host still shows
  unchanged stay (none without a view). No changed path is invented.
  The snapshot includes the root as `.`, counting it against the entry bound; a root change
  is refused by the mandate's canonical file-path rule. Any other action that may change the
  workspace (anything not
  fixed at level 0) keeps only the files whose content the host still shows unchanged. At every
  decision the reference host shows the strategy the workspace's fingerprint and a digest of
  each file: at the start of a drive, and whenever the fingerprint moved with no change the run
  knows of (a person's edit, say), only files whose content still matches what the agent read
  stay. A runner that reports fewer changes than it made, or a change the fingerprint cannot
  see (past its bound, below), is not seen, so the working set can then be stale until the file
  is read again.
- **Finishing on evidence.** Near the end of every request the strategy states where the work
  stands, from the run's own records: the files the run changed, the last result of each
  distinct command and whether the workspace has changed since it ran, and, when the host's
  finish check passed on the current content, that the agent may finish. That section holds
  only what the host computed (step numbers, exit codes, enumerated words), every file name and
  command line as a JSON string, and no command output (the output is in the fenced
  observations); the sentence that the check passed comes only from the host's own check line
  and result. The workspace has changed since a result after any change the run knows of, and
  when the host's fingerprint moved with no change the run knows of. Every command that is
  dispatched runs, and no earlier result is given in its place; a decision that only repeats
  actions already run on an unchanged workspace may be closed by the stall rule without running
  them. A command identical to one that already ran (same words, directory, environment,
  `apply` and wall limit, no network, under the same mandate) on a workspace the host's
  fingerprint shows unchanged since that run is a **repeat**: it runs, its output is shown as
  usual, the evidence states that it ran again, as which earlier step, both exit codes and
  whether the output is identical or different (or, when only part of either output was
  captured, that it was not compared in full), and it counts as no progress for the stall rule
  whatever it printed. The report is the first
  authority and the fingerprint the second: a run can be repeated only when its report is
  complete and names no change and the fingerprint did not move, and anything that reports or
  may make a change (a write, an edit, a command that reports one or fails) means no later run
  is a repeat of an earlier one. The fingerprint covers every path and its type (directories,
  empty ones included), permission bits and modification times (so a `touch` that reaches the
  workspace and changes no byte still counts: a person's, or a command's touch through an
  absolute path, which the example runner reports as a direct change checked against the
  mandate; a touch inside the command's copy is not kept, even under `apply`, and a re-run
  after it is a repeat), file content and link targets (links to files or directories, never
  followed);
  inside `.git`, `node_modules` and the other metadata directories, size and modification time
  stand for content. The host's fingerprint is not part of an action's outcome, so a command
  that only moves a modification time on every run still stalls on its repeated outcome. It
  is bounded at 20,000 entries and 128 MiB of content (about 0.7 s per fingerprint at the
  bound; command and strategy probes are supplemented by engine probes before decisions,
  after model replies and after settled actions): past the bound,
  recognition and the view are off for the run, and the stall rule compares outcomes alone.
  The host's finish check runs whenever a finish needs it: when no check has run on the
  workspace as it is, and again for a later finish after a check that did not pass (what it
  checks may lie outside the workspace), at most three executed checks in a row on the same content,
  after which a finish on that content is rejected on the last result without running it; a
  check that passed on the workspace as it is verifies a later finish without running again.
  Skipped checks and refusals without a result neither spend the cap nor supply a reusable verdict.
  Its "unchanged workspace" test uses the same fingerprint, without the bound. A reply may batch
  up to eight reads beside its four other actions, and reads asked beside other actions are
  answered in the next request that has room, with only delivered or explicitly released entries
  cleared.
- **Requests that fit the model.** The strategy tries complete retained source and observations
  against one input/output budget. The full objective, mandate and accepted member guidance are
  mandatory; guidance is checkpointed by ID so an interrupted acknowledgement does not duplicate
  it. If required input cannot fit even after reducing an adaptive reply reservation, the run
  pauses with `budget_exhausted/context` rather than silently dropping requirements.
  Hosts may pass `NativeDecider(request_fits=...)` to use their actual serialized schema, roles,
  tokenizer and output budget. Without it, the portable estimate remains three characters per
  token with non-ASCII characters counted as whole tokens. `ModelCapabilities.context_tokens=None`
  requires an explicit `input_budget_tokens` administrator bound and makes no capacity claim.
  Output is proportionate to the objective and, when effectful actions are offered, retained
  source including JSON escaping and multibyte text. It respects the binding's reply ceiling;
  unknown output capacity keeps the provider default. A collection too large to rewrite whole
  shares the window between input and output. Tool I/O bounds, notes/log bounds, governance and
  run budgets remain independent.
  Optional evidence, observations, pending reads and files compete for remaining space. Omitted
  source stays reference-readable; stale source is still invalidated by workspace checks.
  Later reads/repairs reclaim optional initial context instead of reserving unused space in every
  first request. They preserve required system instructions and host finish feedback, disclose cuts,
  and close observation fences. Final host send admission remains authoritative.
  Older checkpoints remain readable, but guidance already clipped or removed by an older version
  cannot be reconstructed from them. Finish summaries retain their existing bounded delivery path.
- **Source text and diagnostics.** Compact action history keeps omitted text under separate
  `omitted_text` metadata, never as a replacement `content`, `old_text` or `new_text` argument.
  Its reserved `[omitted_text]` prefix remains intact when diagnostic details are clipped.
  Workspace writes and exact edits reject whole diagnostic/reference representations, including
  historical `<N chars sha256:...>` summaries, digest-only strings, and observation-reference
  objects. Supply actual text, using `read_file` for current source or `read_observation` for
  retained text (which may be stale after a change). No extra source is injected into context.
  Empty, short, incomplete source and embedded diagnostic examples remain valid. Set
  `literal_text: true` only for intentional literal diagnostic text, including matching an
  existing corrupt marker to repair it; the flag is part of the action digest. Descriptors and
  portable handlers share `slimx_agent.source_text.source_text_problem`; hosts composing a
  descriptor check must retain it and validate frozen arguments again before mutation.
  Invalid action arguments get one repair turn, then pause without an output-format downgrade;
  malformed reply formats retain their existing fallback. Older checkpoints remain readable.
- **Stall detection.** A read repeated after something really changed counts as progress; an
  action repeated with the same outcome never does. Only a write, an edit or a command with an
  outcome the run has not seen before (or a pause, an ask, a new drive) opens a new "epoch" in
  which a read is new information; a refused or skipped action, a command that reports it
  changed nothing, and a note identical to one already recorded do not. So a loop that repeats
  an outcome (of writes, edits, commands or refusals) pauses (`repeated_action` or
  `no_progress`) within a few actions, and so does a loop of a command repeated on an unchanged
  workspace (one that prints the time, or reads something outside the workspace), since such a
  repeat counts as no progress whatever it printed; a loop whose outcome differs every time
  because it changes the workspace (a write with a counter) is new each time, and the run's
  budgets bound it.
  Before such a pause the agent gets one reflection turn: its request (purpose `reflect`) says
  what stalled and asks it to finish if the objective is met, take a different action, or ask a
  member. A decision whose actions all already ran under the same progress signature is not run
  unless fresh host fingerprints show an outside change: its actions are skipped
  (`repeated_action`), before the reflection and at the pause alike, so a resume never runs
  them. An empty `list_files` result counts as already run while the fingerprint shows that the
  workspace has not changed since before that listing, whatever else the run did meanwhile.
  If nothing changes in the reflection turn, the run pauses. It is one turn per stall,
  counted as a decision and a model call, so a stall costs at most one more call than without
  it; a reflection owed when a drive stopped is given on resume unless fresh host evidence
  resets the stall.
  A resume of a stalled run gets no new allowance: a stall of writes, edits or commands that
  had its reflection pauses again at once (`no_progress`, with no model call) unless a member
  gave guidance or the host detected an outside workspace change; a drive is a new epoch for
  reads only (files may have changed between drives),
  so a read stall gets one new reflection per resume, as a new stall ended within a few
  decisions. The run's budgets (actions, decisions, model calls) count across resumes.
  A completed workspace `search_files` result with an exact integer `matches: 0` is the same
  outcome when only its literal pattern changes within the same path/glob scope and read epoch.
  Different scopes, nonempty results, failures and fresh epochs remain distinct. Zero hits do not
  prove that something is absent: record scoped findings through an offered action, or batch
  independent reads. The native menu prefers offered
  alternatives after empty-search stalls or an unsuccessful command; explicitly described tools
  retain declaration priority. Its advice uses recorded outcomes, points to project inspection and
  available capabilities, and never invents an installed toolchain. File changes are labelled as changes,
  not verification of the objective; the host still owns acceptance.
- **Written results.** A host that needs the full answer can pass `save_result` to
  `NativeDecider`. It receives the run, decision ID and complete proposed finish text.
  Stage this privately and idempotently under the current lease. Publish only after acceptance
  of that same decision. Pending guidance, cancellation or rejection can leave an unused
  candidate. Recovery can verify the claim again using its ID. Event and checkpoint summaries
  stay short. A failed write, a length stop or an unusable answer cannot certify delivery.
- **Names and bytes.** A file name that is not valid UTF-8 is listed escaped and marked, and
  cannot be read or written. On a case-insensitive or normalizing filesystem, a spelling that
  the filesystem resolves to another existing entry is refused; on a case-sensitive one,
  `Makefile` and `makefile` are different files. File content that is not valid UTF-8 is shown
  by `read_file` and matched by `search_files` with U+FFFD in place of those bytes; `edit_file`
  keeps them exactly (text holding them cannot be matched), so an edit never changes bytes
  outside its replacement. New files get `0o666` less the umask; a replaced file keeps its
  permission bits, never setuid, setgid or sticky.
- **Known limits of the reference host** (not fixed here):
  - The provider key stays readable in the environment of whatever launched the CLI (`sh -c`,
    `uv run`, `env KEY=...`), and `/proc/<parent>/cmdline` shows the state directory: being
    non-dumpable covers the CLI process only.
  - The state directory is protected only by file permissions: a process running as you (any
    command on a runner that attests no isolation included) can rewrite it, and one appended
    journal line is enough to make the next resume restore a wider mandate.
  - The runner, at least, must match what you name with `--runner` at every resume; the mandate
    has no such protection, and only a runner that keeps commands away from the state directory
    closes this.
  - Only the runner's own module and the packages above it are checked for where they load
    from: its own imports resolve normally, so do not run with the workspace on `sys.path`
    (`python -m` from inside it, `PYTHONPATH`, a `.pth` file), and a file can still change in
    the gap between the check and the import.
  - A runner call abandoned after its wall limit plus the grace is not cancelled: it can still
    change the workspace, and the process's exit can cut it off in the middle of a change.
  - A runner that reports fewer changes than it made cannot be detected by the package; the
    working set then trusts a report that is wrong where the host's fingerprint cannot see the
    change.
  - A command repeated on a workspace the fingerprint shows unchanged counts as no progress
    whatever it printed, so a command whose result depends on something outside the workspace
    (the time, a service, a file elsewhere) stalls after two runs: the third identical proposal
    is skipped, and after one reflection the run pauses; guidance, or a change in the
    workspace, lets it go on. To poll, use one command that waits inside itself. A command that
    declares egress (`network` other than `none`) is never a repeat, and that declaration is
    taken as given.
  - Varying `env` or `wall_seconds` on each run escapes repeat recognition; only the run's
    budgets bound such a loop.
  - Under `apply`, the example runner keeps only changes of content and of the executable bit:
    a command's own `touch` or other mode change in its copy is not kept. A change a command
    makes in the workspace itself (through an absolute path) is reported as a direct change,
    modification times and permission bits included (a directory by its type and permission
    bits only), and checked against the mandate.
  - The example runner cannot tell who changed a file in the workspace while a command ran:
    another process's change (an IDE's `git status` rewriting `.git/index`) is reported as the
    command's direct change, and under a protected path it pauses the run as a runner fault. A
    file another process creates and removes meanwhile (a lock file) leaves only its directory's
    modification time, which is not reported.
  - Results owed to the model at one stop beyond the strategy's log (60 entries by default, so
    more than 60 results at one stop) are dropped and only counted.
  - A command that changes the workspace with an identical report and output on every run
    counts as no progress on its repeats.
  - The host cannot detect undeclared external changes. For programmatic runs supply
    `check_revision` and `check_inputs={"fixture": digest}` with current identities on every
    invocation. Changing either invalidates prior credit, even when the command and workspace
    bytes stay identical. An interrupted, uncertain command still needs reconciliation.
  - `identical` and `different` speak for the output as captured; when only part of either
    output was captured (a runner's or the package's cap), the comparison says it was not
    compared in full (`unknown`).
  - The fingerprint does not see ownership, extended attributes or ACLs, inode or hard-link
    identity, a same-size rewrite with its modification time restored inside the metadata
    directories or of an unreadable file, the contents of unreadable directories, changes finer
    than the filesystem's timestamp resolution, or anything outside the workspace.
  - The fingerprint is bounded at 20,000 entries or 128 MiB of content: past it, repeat
    recognition and the strategy's view are off for the run, and the engine cannot detect outside
    edits while its fingerprint is unavailable; the existing outcome-based stall rule applies. A
    fingerprint
    near the bound took about 0.7 s. The finish check's digest (`workspace_digest`) has no bound
    and reads each file whole.
  - With a runner that runs commands in the workspace itself, a finish check that rewrites a
    file, even with identical bytes (a test cache), moves the fingerprint on every run, so every
    finish queues the check again and the finish is never verified (the run pauses
    `finish_deferred`). The runner contract requires that a command run without `apply` keeps
    no change, modification times and permission bits included.
  - Untrusted file names and command lines in the standing evidence are JSON strings: quoted,
    but still readable, with characters outside ASCII as `\u` escapes.
  - A reflection turn that only repeats earlier actions pauses the run at once, even when the
    repeat is a revert, unless fresh host evidence shows an outside change.
  - `command.pack(..., bounded=False)` is for a library host only (the reference host always
    waits bounded): there is no wall bound, so a runner that never returns hangs the drive, and
    an interrupt leaves the step in progress.
  - What the runner does is the runner's: the example runner's commands can start their own
    session (`setsid`) and outlive its kill, read any file you can, and cross mount points in
    its copy.
  - The example runner does not block the network: a command's `network: "none"` is a request
    it does not enforce, so a command can reach the network whatever the mandate says.
  - Ctrl-C outside a command (during a model call, or while a file is being written) is not
    passed to anything: the process stops where it is. An action that had started is left in
    progress, with an unknown outcome a member settles (`slimx-agent resolve`), and a model call
    it cuts off is not cancelled (it may still complete, and be billed, at the provider) and is
    not counted against the model-call budget.
  - An allowed command prefix admits any options and settings after it (`python -m pytest -p
    ...` loads a plugin; an added environment variable such as `PYTEST_ADDOPTS`, another
    working directory), while an `=` entry admits only those words with no added environment
    from the workspace root but still leaves the wall time and `apply` to the model, and the
    command reads whatever it reads (configuration files in the workspace included).
  - Tests are not protected by default, and the finish check runs tests the agent may have
    written.
  - The size estimate (three ASCII characters per token, one token for every other character)
    can still overflow the context with a tokenizer that uses more tokens per character.
  - A journal written before the configuration digest was recorded accepts any stored
    configuration.
  - `resolve --happened` records the member's word, not a verification.
  - Mount points inside the workspace are crossed by listing and search, and a directory above
    the one being walked that is renamed during a walk carries the operation along with it.
- **What is stored.** The journal (`journal.jsonl`) keeps the run, its steps (with their
  arguments, so a `write_file` step holds the content it writes) and the engine's events (the
  run's whole configuration among them, at its creation, every resume and every revision); the
  strategy's checkpoint keeps its notes, a one-line log per action, owed reads and observation
  references (plus a bounded unshown excerpt when no readable store reference exists);
  `observations/` keeps
  the redacted, size-capped text each action observed so a resumed run can read it again;
  `usage.json` the metered model usage. No model prompt or reply is stored unless
  `--record-prompts` is given. Because it holds what the run read and wrote, the directories it
  creates are 0700 and its files 0600. One process at a time: a run holds the directory's lock,
  and a second `slimx-agent run` on it is refused (`guide` may still append guidance).

In Python, `slimx_agent.reference.run_objective(objective, workspace=..., model=...)` does the
same with any `ModelPort`, and returns a `RunOutcome`.

## Guarantees and their limits

- **Gate order.** Permission, then budget, then approval. Grants never imply approval, and
  approval never bypasses a missing grant: an already-approved step is re-checked against the
  run's current grants.
  - The permission gate precedes the budget gate because an honest skip does no work. An
    exhausted budget pauses the run before the next step that would work, never before one that
    would only be skipped.
  - Plan mode: a step that an interrupted drive left `running` is re-checked too. If its grant is
    gone, the engine raises `RunningStepNotPermitted` and writes nothing for the step. It does not
    skip it, because the earlier attempt may already have run. The standalone service answers
    409. Whether a still-permitted `running` step may be re-entered stays the store's decision, at
    the `running` transition.
  - Objective mode: the engine refuses re-entry itself. A step a drive finds `running` has an
    unknown outcome (see **Outcomes**) and is never dispatched again on the engine's own account.
- **Descriptors, two separate answers.** Every action objective mode may dispatch is a complete
  `ActionDescriptor` in `contracts.BUILTIN_ACTIONS` or a host catalog extended from it: its real
  effect level (fixed, or derived from its arguments and never above the declared level), grant,
  idempotency class, resource claims, required claim kinds and argument schema. The plan
  vocabulary additionally carries its legacy plan tier and plan-gate reason, which plan mode
  reads instead of the effect level. An incomplete descriptor, or a schema keyword the subset does
  not enforce, cannot be registered; an objective run dispatches only actions with a descriptor
  and a handler; a plan step of a type outside the plan vocabulary (including the objective-only
  `run_command`) fails as unsupported, as in 0.21.0.
- **One effect-level predicate.** `mandate.level_gate` decides every stop: L3 and above always
  stop, a per-use read stops without consent, and above the automatic level stops.
  - Plan mode: each stored policy is an automatic level — `manual` and `review_checkpoints` L0
    with planner review marks honored (they share one predicate, as before), `auto_complete`
    L2, `every_action` none — applied to the step's legacy tier. The answers are written out as
    finite tests in `tests/test_policy_matrix.py`.
  - Objective mode: `mandate.evaluate` applies the run's mandate capped by its stored policy,
    adds grants (a missing one is refused, never asked) and the resource scope (writable globs,
    protected paths, allowed commands, destinations). Visible arguments that do not match the
    descriptor are refused before any ask, so no approval can make them dispatchable, and so is
    a file path (in the arguments or in the host's claims) that is not in its one exact,
    canonical form: scope is checked against the very string the handler receives, never a
    rewritten one (`actions.path_problem`). It asks whenever an action's claims cannot be
    established — arguments not visible, a required claim kind missing, or an indirect write the
    host cannot resolve — and whenever a write is out of scope or protected by the rule of its
    kind: a **file** claim (`write_file`) only when a protected pattern matches it or a directory
    above it (`actions.file_protected`), a **tree** claim that may be a directory (`stage_files`)
    whenever a protected pattern could match anything beneath it, and in scope only under `**`
    or a literal `dir/**` (`actions.tree_protected`, `actions.tree_in_scope`). Scope fails
    closed: the host states it, and an omitted or empty scope puts nothing in scope, so every
    write and command asks. The limits hosts must honour (literal, case-sensitive matching among them) are
    listed in [`docs/service-contract.md`](docs/service-contract.md).
  - Legacy runs with `approval_policy` null consult only the planner flag in plan mode; hosts
    must hard-gate them at their own dispatch boundary. In objective mode a null policy caps the
    mandate like `manual`.
- **Pre-approval.** Only `web_search` and `web_fetch` (the fixed L1 per-use reads) can be
  pre-approved, only under `auto_complete`, and only from a real list; a junk stored value
  pre-approves nothing.
- **Objective runs.** Before any write the drive checks the lease, reads the mandate and restores
  its loop state from the run's events. The loop checks its stop conditions (typed budgets and
  engine ceilings; the host's progress signature — two unchanged in a row pause, as does
  re-proposing actions that already ran under the same signature, each after one reflection
  turn (`DecisionContext.reflection`); three rejected finishes),
  takes pending member guidance (which resets the stall state), asks the decider, records the
  decision, then evaluates, admits (the host binds its receipt to the verdict's mandate and
  action digests), invokes and observes each proposed action, one at a time. The lease is
  checked before every store write and host call, so `LeaseLost` means no further write. An
  approved or admitted action whose recorded digests no longer match — the mandate, its
  arguments, or for an indirect write the claims the host resolves again before every dispatch —
  is evaluated again. Every stop is a pause with a typed `reason_code`, a failing host seam
  included (`host_error`, naming the callback). Only `act` decisions carry actions; `finish` is
  a request the host verifies, and an accepted one never completes a run while a proposed action
  has not run (`open_actions`). Guidance is advisory and never changes the mandate; it supersedes
  every action that has not started — pending, parked on an ask, or approved — and never one
  already dispatched. A superseded action stays closed whatever a host writes on it later
  (`superseded`), its skip says whether a two-stage action had prepared its effect, and an
  approval never carries over to a re-proposal.
- **Outcomes.**
  - `completed`, `skipped`, and `failed` are the only terminal step states the engine writes.
  - What a handler raises decides which. This is the whole contract, and
    `tests/test_engine.py` pins it on a store that accepts every write:

    | A handler raises | The engine | Meaning |
    | --- | --- | --- |
    | `StepExecutionError` | writes `failed`, fails the run, calls the hook (objective mode: an observation) | a genuine failure; the effect did not happen |
    | `StepNotApplicable` | writes `skipped`, continues | required inputs were absent |
    | `StepActionPrepared` | re-reads the step, re-enters the gates | the host prepared a new action generation |
    | `StepOutcomeUnknown` | writes no terminal state or event; plan mode ends the drive and re-raises, objective mode retries or pauses (below) | the outcome was not observed, or the handler cannot know it |
    | any other `Exception` | rolls back, writes `failed`, fails the run (objective mode: an unknown outcome, as for `StepOutcomeUnknown`) | a bug in the handler |
    | a `BaseException` that is not an `Exception` | writes nothing further, propagates | a host control signal |

  - A host that means "I cannot tell whether this ran" (an admission ledger conflict, a lost
    lease, an entry already in progress) must raise `StepOutcomeUnknown` or a subclass of it.
    An ordinary exception is projected as a failure unless the host's store refuses the write,
    and a guarantee that depends on the store refusing is not one the engine makes.
  - A prepared action generation re-enters the gates, and an earlier approval never carries
    over.
  - An unknown outcome (`StepOutcomeUnknown`) gets no terminal write; the host's durable
    invocation record decides what happened. Plan mode ends the drive with no retry. Objective
    mode retries an action whose descriptor is `replay_safe` (a read, model reasoning, offline
    execution on a snapshot) once per action, counted across drives (an L0 read once per drive),
    under a new retry generation the host opens, recorded as `agent.action.retried`; any other
    action pauses the
    run with `outcome_unknown`, and every later drive that finds the step still `running` pauses
    again without dispatching it, until the host moves it to a terminal state or back to
    `pending` under a new generation.
- **Run completion.** A drive writes a terminal run status exactly when it appends that
  status's terminal event (`agent.run.completed` or `agent.run.failed`) and calls `on_run_end`
  once. Pause, cancel, an approval stop, a budget pause and an unknown outcome write none of the
  three.
  - A step failure is reported once per run, across drives. When a drive finds its first
    unfinished step already `failed`, it fails the run and reports the failure only if the log
    holds no `agent.run.failed` for that step; a host that re-opens a failed run gets no second
    event and no second hook call.
  - The match is by step id. A host that resets a failed step for retry and later fails it again
    outside the engine must append its own terminal event.
- **"Completed" means the loop finished.** A `completed` run status means every step reached
  `completed` or `skipped` without a stop. It is not a verified deliverable. Criterion-level
  acceptance, checked artifacts, and exact-snapshot executable checks are host
  responsibilities.
- **This package executes no command.** Execution is an action (`run_check`, `run_command`)
  whose effect class the mandate governs (`run_command`: `sandbox_compute`,
  `working_copy_write` or `egress`, derived from its parameters) and whose handler the host
  supplies through an isolated runner it must attest. The former `/internal/run-check`
  endpoint, which ran commands in a mutable shared workspace, was retired in 0.22.0; the service
  refuses to start while `SLIMX_AGENT_ENABLE_RUN_CHECK` is set to any value.

## Delegating to an external agent

Model integration and agent integration are different things. An external agent harness (Claude
Code, Codex) brings its own loop, tools and context; SlimX-Agent does not pretend it is a chat
model and does not translate its internal actions into steps. `slimx_agent.delegation` (core,
standard library only) fixes what crosses the boundary: a `DelegationRequest` (objective,
deliverables, workspace, context references, offered host capabilities, the authority rendered
from the mandate, budgets, an optional session to resume), a stream of events, and a
`DelegationResult` with two labels that are truthful for the session that actually ran:

- `control`: `per_action` (the host decided every action before it ran), `escalations_only` (only
  what the harness escalates), or `environment_only` (nothing beyond the environment the host
  prepared);
- `observation`: `per_action` (each action seen as it happened) or `final_only`.

`run_delegation(agent, request, mandate)` snapshots the workspace, runs the session under a
`DelegatePolicy` derived from the mandate (writes by `Mandate.write_verdict`, commands by
`command_allowed`, destinations by the scope; reads confined to the workspace; non-canonical,
symbolic-link and unclassifiable paths and actions refused; an ask becomes a refusal the delegate
can read unless the host gives an asker), enforces the wall-clock budget by interrupting, waits
for admitted host handlers to return (the host owns their deadlines), then
computes the source delta **itself** from the directory and checks it again. A change the policy
would not have allowed — for example a file a shell command wrote — is a violation: the result is
`failed` and the delta is kept for inspection. Only an explicit allowlist of the parent
environment reaches the adapter; the adapter owns its provider's credentials.

**The enforceable boundary is the environment.** Run a delegate only in an environment you are
willing to give that agent: an isolated container with an exact copy of the authorized source, no
credentials but its own, network limited to its model endpoint, and resource and time limits.
Per-action governance is added where a harness offers it, and the result says which level
applied. What a host can claim depends on the adapter:

| Adapter | `control` at best | `observation` at best | What it cannot see or stop |
| --- | --- | --- | --- |
| `adapters.claude_code` (extra `claude`, Claude Agent SDK) | `per_action`: every tool call passes a `PreToolUse` hook that asks the host (fails closed) | `per_action` (`PostToolUse` / `PostToolUseFailure`) | what a `Bash` command does beyond its command line (its file writes are judged by the delta afterwards); server-side tools the API runs for the model (reported, and they withdraw `per_action`); the adapter confines no command itself: the CLI's own bubblewrap sandbox (with the credential scrub) does what it does, and built-in file tools run in the CLI process outside it |
| `adapters.codex` (extra `codex`, official Python SDK 0.173.0 / app-server) | `escalations_only`: only what its sandbox escalates can be answered | `per_action` (command and file-change items) | everything its sandbox allows without asking; prepared same-platform login and host isolation are operator prerequisites |
| Any adapter without approvals | `environment_only` | as its events allow | everything inside the session; only the delta and the environment bound it |

The Claude Code adapter starts the CLI bundled in the SDK wheel through a private launcher that
clears the environment (`env -i`) except for named variables, with `setting_sources=[]`, a fresh
private `HOME` and `TMPDIR` per session and a `CLAUDE_CONFIG_DIR` outside the workspace, and asks
for the CLI's credential scrub, which on Linux runs the commands it spawns under bubblewrap (the
adapter refuses to start without `bwrap` unless the scrub is turned off). It reads no credential
itself. `env -i` does not keep secrets from commands: a process of the same user can read
`/proc/<pid>/environ` of the host process that called `run_delegation`, so that process must
hold no secret beyond the harness credential (or the CLI must run as another user or in its own
PID namespace). The package still executes no command: the SDK starts the harness, and the
adapter only writes its launcher, reads `/proc` (the status and environment of every process of
the user, held in memory and never logged) to find what a session left running, and signals
those processes of the harness it started (the whole surface is listed in
[`docs/delegation.md`](docs/delegation.md)). A cost budget binds only where Claude Code prices
the model: an unpriced model or any `base_url` (a gateway, even one set to the default
endpoint) leaves it in `unenforced_budgets`. The example and its live probe
([`examples/delegate_claude_code.py`](examples/delegate_claude_code.py)) are for a disposable
container, and the probe runs only under a directory outside any project tree.

The optional Codex adapter uses the official pinned SDK and bundled app-server. It supports
host dynamic tools, steering, interruption, scope-bound resume and structured results, with
**escalation-only** approval control and unknown cost. It requires an explicitly prepared,
same-platform Codex home; it neither starts login nor copies credentials. See the
[Codex contract and limits](docs/delegation.md#codex-slimx_agentadapterscodex-extra-codex) and
[opt-in example](examples/delegate_codex.py). SDK-typed offline tests pass; live login and runtime
behavior are not operationally verified.

## Static contracts

The engine boundary is typed and checked with `mypy --strict`, and the package ships `py.typed`:

```python
from slimx_agent import engine
from slimx_agent.tools import ToolRegistry

registry: ToolRegistry[Session, AgentRun, AgentStep, ExecProfile] = ToolRegistry()
registry.register("model_call", handle_model_call)  # a wrong handler shape is a type error
engine.execute_run(SqlRunStore(session), registry, run, profile=profile)
```

- **Structural views.** `RunView`, `StepView`, and `ProfileView` describe exactly the fields
  the engine reads.
- **Generic boundaries.** `RunStore[RunT, StepT, ContextT]` and
  `ToolRegistry[ContextT, RunT, StepT, ProfileT]` tie one host's store, handlers, and run
  objects together.
- **Enforced by tests.** `tests/typing/` holds conformance fixtures that must pass, and
  deliberately wrong adapters that must fail with exact diagnostics.

Static types do not validate hostile input at runtime. The standalone wire boundary also
parses strictly at runtime.

## Install

There is no package-index release yet. Consume an exact source commit:

```bash
pip install "slimx-agent @ https://github.com/slimx-ai/SlimX-Agent/archive/<commit>.tar.gz"
pip install "slimx-agent[service] @ https://github.com/slimx-ai/SlimX-Agent/archive/<commit>.tar.gz"
```

The core install needs only pydantic. The `service` extra adds FastAPI, uvicorn, and httpx; the
`slimx` extra adds the `slimx` model library that `slimx-agent run` uses. The `claude` extra adds
the Claude Agent SDK for `slimx_agent.adapters.claude_code`; its platform wheel bundles the
Claude Code CLI (about 170 MB). The development install does not download it; the `claude-test`
extra pins it exactly for the adapter's own tests. The `codex` extra pins the official
`openai-codex==0.173.0` and its bundled CLI; default development installs download neither SDK.
Release identity and the gated release procedure are in [`docs/release.md`](docs/release.md);
changes are in [`CHANGELOG.md`](CHANGELOG.md).

## Development

These commands are the CI gate, run on Python 3.12 and 3.13 at the exact PR head:

```bash
pip install -e '.[dev,service]'
python scripts/check_version.py        # one version: source, pyproject, changelog, metadata, health
ruff check . && ruff format --check .
mypy                                   # strict, package + scripts
pytest --cov --cov-report=json:coverage.json
python scripts/check_coverage.py coverage.json
python scripts/verify_distribution.py  # build sdist+wheel; install and import outside the tree
```

Without the Claude Agent SDK the Claude Code adapter's tests skip and the coverage gate leaves the
adapter out of the total. A separate CI job (Python 3.12) installs it and checks the adapter:

```bash
pip install -e '.[dev,service,claude-test]'  # the pinned SDK (about 170 MB)
mypy                                           # the adapter against the SDK's real types
pytest tests/test_claude_code_adapter.py --cov --cov-report=json:coverage.json
python scripts/check_coverage.py coverage.json --extra claude
python scripts/verify_distribution.py --extra claude
```

The Codex adapter has its own optional CI job and floor:

```bash
pip install -e '.[dev,service,codex]'
mypy
pytest tests/test_codex_adapter.py tests/test_package.py --cov --cov-report=json:coverage.json
python scripts/check_coverage.py coverage.json --extra codex
python scripts/verify_distribution.py --extra codex
```

Tests are offline: no provider, database, or host service; models are scripted. The one live
test (`tests/test_live_slimx.py`) is skipped unless `SLIMX_AGENT_LIVE=1` is set where model
credentials are authorized, and the Claude Code live tests unless `SLIMX_LIVE_CLAUDE=1` is.
Contributor rules for this repository are in [`AGENTS.md`](AGENTS.md).

## License

MIT — see [LICENSE](LICENSE).
