# AGENTS.md — SlimX-Agent

Rules for coding agents and contributors working in this repository.

## Ownership

- This is a public, MIT-licensed, dependency-light package, and each tier has an allowlist:
  - The **core** modules are `actions`, `contracts`, `tools`, `runtime`, `store`, `mandate`,
    `objective`, `policies`, `engine`, `host_client`, `http_store`, `http_tools`,
    `http_objective`, `delegation`, `source_text`, and `context`. They import only the standard library and
    this package at module level.
  - `planner` and `planning` may add `pydantic`.
  - `service` may add the `service` extra.
  - `adapters.claude_code` may add the `claude` extra (`claude-agent-sdk`); `adapters.codex` may
    add the `codex` extra (`openai-codex`, including its official bundled CLI). An adapter keeps
    its provider's authentication and session state to itself, and no core module imports
    `slimx_agent.adapters`.

  A guard test enforces these allowlists exactly.
- Host integration is owned by the consuming host, not here. For SlimX-AI ControlRoom, these
  own adoption, sequencing, the cross-repository register, and dependency pins:
  - its `AGENTS.md`;
  - its sole roadmap, `docs/roadmap.md`;
  - `docs/architecture/agent-runtime.md`;
  - `docs/compatibility-matrix.md`.

  Do not copy host plans or status into this repository.
- Never add an agent framework (LangChain, LangGraph, CrewAI, AutoGen, the OpenAI Agents SDK)
  as a dependency.

## Invariants

- **Nothing undeclared dispatches.** Every action is a complete `ActionDescriptor` (the
  catalog refuses anything less, including schema keywords the subset does not enforce). A
  built-in descriptor also needs:
  - its real effect level, decided from the `EffectLevel` definitions, and — for the plan
    vocabulary — its explicit legacy plan tier and reason, with a row in
    `tests/test_policy_matrix.py`; a level that differs from the plan tier is recorded in
    `tests/test_mandate.py`;
  - a strict argument schema when it reaches scoped resources, or host-resolved claims when its
    arguments cannot show what it writes;
  - a host handler, coordinated with the host.

  The policy tables are derived from descriptors; never add a second table beside them.
- **Fail closed where a claim cannot be established.** Visible arguments that do not match the
  descriptor are refused before any ask, whatever was approved. An action whose claims are unseen,
  missing a required kind (from an extractor or a profile function) or, for an indirect write,
  unresolved by the host asks; it is never admitted automatically. Scope fails
  closed too: an omitted or empty mandate scope puts nothing in scope, never an implicit `"**"`.
- **Never weaken the gates or the boundary:**
  - permission-before-approval, including re-checking approved and running steps;
  - L3 and above always ask, and an automatic decision never clears them;
  - a missing grant is refused, and approval never supplies it;
  - the stored approval policy caps an objective mandate;
  - an ask or admission is bound to the mandate and action digests (an indirect write's digest
    covers the claims the host resolves before every dispatch); a mismatch is evaluated again;
  - in objective mode the engine never re-enters a step left `running`: it is an unknown
    outcome (one recorded retry if `replay_safe`, else an `outcome_unknown` pause) until the host
    resolves it; a failing host seam pauses with `host_error`;
  - the read-only (fixed L1 per-use) pre-approval allowlist;
  - no terminal step state without an authoritative outcome (objective mode: an undeclared
    exception from an action is an unknown outcome);
  - no automatic retry, except one recorded retry per `replay_safe` objective action (an L0
    read: once per drive);
  - plan mode stays byte-compatible (`tests/test_plan_equivalence.py`) and keeps the 0.21.0
    vocabulary;
  - per-request lease fencing, and in objective mode the lease checked before every store write
    and host call;
  - engine ceilings no mandate can remove;
  - strict wire parsing, mandates included (unknown fields refused).
- **Policy semantics are persisted.** Changing what a stored `approval_policy` or a mandate
  field means is a new, versioned contract with a migration plan, never a silent edit.
- **The planner sets no step limit.** `PlanRequest.max_proposed_steps` is the caller's explicit
  limit on a model's own reply. Do not add a default, and never count steps that a repair, a
  document, a template or a stored plan supplies. A breaking change to `PlanRequest` raises
  `planner.CONTRACT`.
- **This package executes no command.** Execution is an action whose effect class the mandate
  governs and whose isolation the host must attest. Do not reintroduce a runner here.
  `tests/test_package.py` scans the package source as a guard against reintroducing a runner by
  accident, not a proof: it rejects direct imports of the modules that start processes
  (aliased, or imported by a literal name) and direct uses of the `os` functions that do. The
  example host runner lives in `examples/` and never ships in the wheel.
  An external-agent adapter (an optional extra, `adapters.claude_code` or `adapters.codex`) is not
  a runner: it runs no command line an agent or a model chose. It starts that agent's own harness through the
  agent's official SDK, and may signal processes of the harness it started (to end what a session
  left running; finding them may read `/proc` for every process of the user, which it keeps in
  memory and never logs). The environment the host gives the harness bounds what the harness
  does, and the adapter must say what it could not control or observe (a delegation result's
  `control`, `observation` and `unenforced_budgets`; see `docs/delegation.md`). It passes the
  scan above as it stands; an adapter that needs an exemption from it needs a reviewed change to
  this rule.
- **Delegation claims only what it has.** A `DelegationResult`'s `control` and `observation`
  labels never exceed the adapter's static capabilities or the runner's own evidence; the
  runner computes the workspace delta itself; only an explicit environment allowlist reaches an
  adapter. Adapter tests run against scripted doubles built from the SDK's own types; a live run
  is opt-in and never part of the gate.

## Workflow

- Change the version only in `slimx_agent/__init__.py`, together with a matching `CHANGELOG.md`
  heading. Never tag, publish, or move a release without explicit release authorization; see
  `docs/release.md`.
- Run the CI gate locally before proposing a change:

  ```bash
  pip install -e '.[dev,service]'
  python scripts/check_version.py
  ruff check . && ruff format --check .
  mypy
  pytest --cov --cov-report=json:coverage.json && python scripts/check_coverage.py coverage.json
  python scripts/verify_distribution.py
  ```

  The default install does not download the Claude Agent SDK: the adapter's tests skip, and the
  coverage gate leaves the adapter out of the total. When you change the adapter, also run its
  own gate (the `claude-adapter` CI job, one Python version):

  ```bash
  pip install -e '.[dev,service,claude-test]'
  mypy
  pytest tests/test_claude_code_adapter.py --cov --cov-report=json:coverage.json
  python scripts/check_coverage.py coverage.json --extra claude
  python scripts/verify_distribution.py --extra claude
  ```

  The Codex adapter has the same separate gate (`codex-adapter` CI job): install
  `.[dev,service,codex]`, run strict `mypy`, run `tests/test_codex_adapter.py` and
  `tests/test_package.py` with coverage, then use `--extra codex` for both coverage and distribution
  checks. The SDK and bundled runtime are pinned exactly; no credential or running harness is
  needed. Its control ceiling is escalation-only, and a prepared Codex home is an explicit
  operator prerequisite, not proof of runtime isolation.

- Tests stay offline and deterministic: no provider, database, host service, credentials, or
  GPU.
