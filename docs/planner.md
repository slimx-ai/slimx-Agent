# The planner

`slimx_agent.planner` is the one owner of what a plan is, how a model is asked for one, and how
its reply becomes a checked plan. It takes plain data and returns plain data. It needs `pydantic`
and nothing else outside the standard library.

```python
from dataclasses import replace

from slimx_agent import planner

request = planner.PlanRequest(
    goal="Make a tide clock",
    shape="build",
    max_proposed_steps=None,
    offered=(
        planner.StepOption("write_file", "create one file."),
        planner.StepOption("package_artifact", "package the result."),
    ),
)
prompt = planner.render(request)  # the text and the reply schema: measure, then send
reply = host_model_call(prompt.text, prompt.schema)  # the host's own transport
try:
    review = planner.read_review(request, reply, delivery="browser")
    plan, changes = review.plan, review.changes
    feedback = ""
except planner.PlanValidationError as refused:
    feedback = str(refused)
if feedback:  # render and send once more, if the host's own retry rule allows it
    request = replace(request, context=replace(request.context, feedback=feedback))
```

## Reviewing repairs before approval

The host can identify acceptable evidence sources by original proposal position.
For example, step 1 proposes an unsupported price lookup and step 2 writes
the report. With `requirement_producers={"current-price": [1]}` the call to
`read_review` raises `MissingEvidence`. Its `changes` identify the dropped lookup
and the report's move from position 2 to 1. The report never inherits the lookup's
obligation. A host that independently verified the same condition on current inputs
can pass `independently_verified=frozenset({"current-price"})`. The repaired plan
still needs approval. A direct reference to the removed step remains invalid.

Choose `delivery="library"` to keep a JavaScript library without a generated page.
Use `"browser"` for a browser entry point or `"graph"` to preserve reviewed file
ownership without inferring a page. An unspecified delivery keeps the earlier
file-based defaults. Only original proposed steps count toward the caller's limit.
Generated actions must still pass the same tool and readiness checks.

## What each side owns

| The package | The host |
|---|---|
| The request contract, the prompt and the reply schema | Which step types are offered, and what is ready |
| Salvage, validation and the feedback text | Model calls, retries, cancellation, capacity and egress |
| Build repair, research extension, step references | Grants, approval, budgets, execution and receipts |
| The Progressive document: reading, edits, order, steps | Storage, history, review screens and events |

A plan authorizes nothing. Preserved `params` and references are proposals, and the host's
permission, approval and execution gates apply to them unchanged.

When a run requires iterative research, call `planner.with_research_checkpoint(plan)` and
validate the returned plan against the offered tools and current readiness. This preserves
a proposed checkpoint and adds one only when missing. Progressive graph requests carry
clarifications and corrections in `PlanContext.feedback`. The host decides whether to retry.

## Rules a host can rely on

- **One request, one prompt.** `render` serves sizing, every attempt and the send. It never cuts
  text to fit. A host that must fit a window shortens the `PlanContext` it owns and renders again.
- **No default step limit.** `max_proposed_steps` has no default. `None` means no limit; a number
  is the caller's explicit limit on what a model may write in one reply. Steps that a repair adds,
  a document derives, a template holds or a run stored earlier are never counted against it.
- **Inputs are never changed.** Reading, repairing and editing return new objects.
- **The contract is versioned.** `PlanRequest.contract` must equal `planner.CONTRACT`. Another
  value raises `PlanContractError`, as does an unknown shape or step type, or a limit that is not
  a positive whole number. Prompt wording may change in any release and is not part of it.
- **Stored plans stay readable.** `validate_plan(data)` without `offered` checks a plan against
  the shared vocabulary only, so an old plan does not depend on what is offered today.

## Shapes

| `shape` | Asks for | Read the reply with |
|---|---|---|
| `steps` | An ordinary plan | `read` |
| `build` | A plan that writes files | `read`, then `repair_build` |
| `change` | A change to a saved application | `read`, then `repair_build` |
| `graph` | A Progressive document (`progressive_plan.v1`) | `graph.normalize_plan` |

With `native_schema`, a provider that enforces a JSON schema gets file steps with their own shape,
and `request.names_files` is true: pass the reply through `ordered_build_proposal` before `read`.

`graph.derive_steps` turns a reviewed document into one write per file and one check per stage, at
any size. `graph.admit` then applies the ordinary checks and refuses the plan when a file the
member asked for has no owning component. A host passes its own path rule to `normalize_plan` and
`apply_edit`.

Two questions need a host's language parsers: whether text is a placeholder, and which file a step
names. Pass them to `repair_build` as `BuildChecks`. Without them nothing is called a placeholder,
and a write must name its file.

`slimx_agent.planning` keeps the earlier names as thin calls into this module.

### Evidence batches

A host can offer `apply_annotations` for an explicitly authorized annotation task. Its only
input is `input_refs.step_outputs` with the positions of earlier `model_call` steps. Each such
call has a nonempty `params.annotation_window` key assigned by the host. A step copied to a new
plan must keep its producers. A checkpoint cannot add the write, and a continuation cannot carry
a previous run's proposals as authority to write.

The planner checks structure. The host must independently verify successful same-run producers,
the authorized document revision, the material delivered to each call, and the exact batch
before persisting. The existing `evidence_write` grant and approval policy still apply.

### Scheduling component plans

For newly derived Contract and Progressive plans, providers precede consumers. A cycle
forms one group. When several groups are ready the earliest declared member wins, and
members within a group run in declaration order. The schedule lists all cycle members
under `cyclic`, including self-dependencies. This can change the order of new cyclic plans.
Continue an approved run from its stored steps to preserve its reviewed sequence.

A selective rerun filters the full order, including dependencies through unchanged files.
Given storage → state → controls, selecting controls and storage writes storage first.
Passing `only=[]` requests just the assembled check. Omitting `only` builds the full plan.
