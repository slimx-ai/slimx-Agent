"""Opt-in, host-owned admission before every chargeable model call.

The host provides a binding upper bound for the final request and each capped
unit, including the reply. A port must expose each chargeable attempt separately,
including retries. A provider with unpredictable charges cannot offer this mode.
A failed acknowledgement, unlike an explicit refusal before entry, leaves the
attempt reserved until the host obtains a receipt. No model content is stored.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from slimx_agent.model import ModelPort, ModelRefused, ModelReply, ModelRequest
from slimx_agent.objective import Usage
from slimx_agent.reference.state import PRIVATE_FILE, private_directory, write_atomically


@dataclass(frozen=True)
class BudgetSnapshot:
    """Measured usage, outstanding holds, uncommitted capped amounts and receipt IDs."""

    used: Usage
    reserved: Usage
    remaining: Usage
    pending: tuple[str, ...]
    purposes: dict[str, int]
    pending_unit: str


@dataclass
class _Attempt:
    owner: str
    purpose: str
    token_bound: int | None
    cost_bound: float | None
    tokens: int | None = None
    cost: float | None = None

    def pending(self) -> str:
        if self.token_bound is not None and self.tokens is None:
            return "tokens"
        if self.cost_bound is not None and self.cost is None:
            return "cost"
        return ""

    def exceeded(self) -> str:
        if self.token_bound is not None and (self.tokens or 0) > self.token_bound:
            return "tokens"
        if self.cost_bound is not None and (self.cost or 0) > self.cost_bound:
            return "cost"
        return ""


def _amount(value: float | None) -> Fraction:
    # Preserve the exact decimal price through comparisons, including 0.1 + 0.2.
    return Fraction(str(value or 0))


def _totals(records: dict[str, _Attempt], cap: Usage, quote: Usage | None = None) -> BudgetSnapshot:
    rows = records.values()
    tokens = sum(r.tokens or 0 for r in rows)
    costs = sum((_amount(r.cost) for r in rows), Fraction())
    held_tokens = sum(r.token_bound or 0 for r in rows if r.tokens is None)
    held_costs = sum((_amount(r.cost_bound) for r in rows if r.cost is None), Fraction())
    left_tokens = None if cap.tokens is None else cap.tokens - tokens - held_tokens
    left_cost = None if cap.cost is None else _amount(cap.cost) - costs - held_costs
    if quote is not None:
        if left_tokens is not None and (quote.tokens is None or quote.tokens > left_tokens):
            raise ModelRefused("no fitting token bound for this attempt", limit="tokens")
        if left_cost is not None and (quote.cost is None or _amount(quote.cost) > left_cost):
            raise ModelRefused("no fitting cost bound for this attempt", limit="cost")
    return BudgetSnapshot(
        used=Usage(
            tokens if all(r.tokens is not None for r in rows) else None,
            float(costs) if all(r.cost is not None for r in rows) else None,
        ),
        reserved=Usage(held_tokens, float(held_costs)),
        remaining=Usage(
            None if left_tokens is None else max(0, left_tokens),
            None if left_cost is None else max(0.0, float(left_cost)),
        ),
        pending=tuple(key for key, r in records.items() if r.pending()),
        purposes=dict(Counter(r.purpose for r in rows)),
        pending_unit=next((r.pending() for r in rows if r.pending()), ""),
    )


class StrictBudget:
    """Shared root for related runs on the same private POSIX filesystem.

    Use a dedicated ledger file outside the workspace. Reopen it with the same
    limits on resume. The optional host callback receives the durable attempt ID
    before port entry so the host can correlate receipts, including after a crash.
    Only the host can reconcile a lost receipt. Never infer zero from an error.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        reserve_for: Callable[[ModelRequest], Usage],
        max_tokens: int | None = None,
        max_cost: float | None = None,
        before_send: Callable[[str, ModelRequest], None] | None = None,
    ) -> None:
        self.path = Path(path).resolve()
        self._cap = Usage(max_tokens, max_cost)
        if self._cap == Usage():
            raise ValueError("specify at least one strict budget")
        self._quote = reserve_for
        self._before_send = before_send
        self.id = ""
        with self._ledger(write=True):
            pass

    @contextmanager
    def _ledger(self, *, write: bool = False) -> Iterator[dict[str, _Attempt]]:
        import fcntl

        directory = private_directory(self.path.parent)
        lock = self.path.with_name(f".{self.path.name}.lock")
        with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR, PRIVATE_FILE), "r+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            records: dict[str, _Attempt] = {}
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if data["cap"] != asdict(self._cap) or (self.id and data["id"] != self.id):
                    raise ValueError("strict budget identity or limits changed")
                self.id = data["id"]
                records = {key: _Attempt(**row) for key, row in data["attempts"].items()}
            elif self.id:
                raise ValueError("strict budget ledger is missing")
            else:
                self.id = uuid.uuid4().hex
            yield records
            if write:
                data = {
                    "id": self.id,
                    "cap": asdict(self._cap),
                    "attempts": {key: asdict(row) for key, row in records.items()},
                }
                write_atomically(self.path, json.dumps(data, allow_nan=False))
                descriptor = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)

    def snapshot(self, owner: str | None = None) -> BudgetSnapshot:
        """For a child report only its own spend. Its local cap is supplied at admission."""
        with self._ledger() as records:
            if owner is None:
                return _totals(records, self._cap)
            return _totals({k: r for k, r in records.items() if r.owner == owner}, Usage())

    def summary(self) -> str:
        """Show root amounts independently of the current run's local mandate."""
        state = self.snapshot()
        parts = []
        for name in ("tokens", "cost"):
            limit = getattr(self._cap, name)
            if limit is not None:
                used = getattr(state.used, name)
                parts.append(
                    f"{name} {used if used is not None else 'unknown'}/{limit} used, "
                    f"{getattr(state.reserved, name)} reserved, {getattr(state.remaining, name)} remaining"
                )
        return f"strict shared budget ({len(state.pending)} pending): " + "; ".join(parts)

    def reconcile(self, attempt_id: str, actual: Usage) -> None:
        """Merge reported dimensions once. A duplicate receipt cannot release funds twice."""
        with self._ledger(write=True) as records:
            row = records[attempt_id]
            for name in ("tokens", "cost"):
                amount = getattr(actual, name)
                if amount is not None:
                    if getattr(row, name) not in (None, amount):
                        raise ValueError(f"conflicting {name} receipt for {attempt_id}")
                    setattr(row, name, amount)
        # Keep a genuine charge even if the supplier broke the promised bound.
        if exceeded := row.exceeded():
            raise ModelRefused("provider exceeded its strict reservation", limit=exceeded)

    def _reserve(
        self, owner: str, request: ModelRequest, local: Usage, max_calls: int | None
    ) -> str:
        quote = self._quote(request)
        if not isinstance(quote, Usage):
            raise ModelRefused(
                "an explicit bound is required for strict admission",
                limit="tokens" if self._cap.tokens is not None else "cost",
            )
        attempt_id = uuid.uuid4().hex
        with self._ledger(write=True) as records:
            own = {k: r for k, r in records.items() if r.owner == owner}
            for previous in records.values():
                if exceeded := previous.exceeded():
                    raise ModelRefused("provider exceeded its strict reservation", limit=exceeded)
                if previous.owner == owner and (pending := previous.pending()):
                    raise ModelRefused("reconcile the pending strict attempt", limit=pending)
            if max_calls is not None and len(own) >= max_calls:
                raise ModelRefused("model-call budget reached", limit="model_calls")
            _totals(records, self._cap, quote)
            _totals(own, local, quote)
            records[attempt_id] = _Attempt(
                owner,
                request.purpose,
                quote.tokens if self._cap.tokens is not None or local.tokens is not None else None,
                quote.cost if self._cap.cost is not None or local.cost is not None else None,
            )
        return attempt_id

    def send(
        self,
        port: ModelPort,
        request: ModelRequest,
        *,
        owner: str,
        local: Usage,
        max_calls: int | None,
        abandoned: Callable[[], int],
    ) -> ModelReply:
        """Enter the port only after the root and child reservations are durable."""
        attempt_id = self._reserve(owner, request, local, max_calls)
        if self._before_send is not None:
            self._before_send(attempt_id, request)
        previous = abandoned()
        try:
            reply = port.complete(request)
        except ModelRefused:
            if previous == abandoned():
                with self._ledger(write=True) as records:
                    del records[attempt_id]
            raise
        report = reply.usage
        tokens = None
        if report.input_tokens is not None and report.output_tokens is not None:
            tokens = report.input_tokens + report.output_tokens
        self.reconcile(attempt_id, Usage(tokens, report.cost))
        with self._ledger() as records:
            if pending := records[attempt_id].pending():
                raise ModelRefused(f"reconcile strict attempt {attempt_id}", limit=pending)
        return reply
