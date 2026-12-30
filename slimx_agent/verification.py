"""Portable identity for a host's accepted condition and the evidence it earned.

The host owns the identity of the subject (including its bytes), checker and every
external input. The digest is an equality test, never a signature or authority to
supply a verdict. Do not construct evidence from a model's claims.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

_SCHEMA = "slimx-verification/1"


@dataclass(frozen=True)
class VerificationClaim:
    requirement_id: str
    condition_id: str
    wording: str
    revision: str
    checker_id: str
    subject_id: str
    inputs: tuple[tuple[str, str], ...] = ()
    mandatory: bool = True

    def __post_init__(self) -> None:
        required = (
            self.requirement_id,
            self.condition_id,
            self.wording,
            self.revision,
            self.checker_id,
            self.subject_id,
        )
        if not all(isinstance(s, str) and s.strip() for s in required):
            raise ValueError("verification requires explicit identities and the accepted wording")
        if type(self.mandatory) is not bool:
            raise ValueError("mandatory must be boolean")
        if (
            not isinstance(self.inputs, tuple)
            or not all(
                isinstance(pair, tuple)
                and len(pair) == 2
                and all(isinstance(s, str) and s.strip() for s in pair)
                for pair in self.inputs
            )
            or len(dict(self.inputs)) != len(self.inputs)
        ):
            raise ValueError("expected unique named input versions")
        object.__setattr__(self, "inputs", tuple(sorted(self.inputs)))

    def to_json(self) -> dict[str, Any]:
        return {"schema": _SCHEMA, **asdict(self), "inputs": dict(self.inputs)}

    @classmethod
    def from_json(cls, record: Mapping[str, Any]) -> VerificationClaim:
        values = dict(record)
        inputs = values.pop("inputs", None)
        if (
            values.pop("schema", None) != _SCHEMA
            or not isinstance(inputs, dict)
            or set(values) != set(cls.__dataclass_fields__) - {"inputs"}
        ):
            raise ValueError("unsupported or malformed verification claim")
        return cls(**values, inputs=tuple(inputs.items()))

    @property
    def digest(self) -> str:
        data = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class VerificationEvidence:
    claim_digest: str
    status: Literal["passed", "failed", "unverified", "inapplicable"]
    reference: str
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in ("passed", "failed", "unverified", "inapplicable"):
            raise ValueError("unknown verification status")
        if not all(isinstance(x, str) for x in (self.claim_digest, self.reason, self.reference)):
            raise ValueError("verification evidence fields must be strings")
        if self.status in ("passed", "failed") and not self.reference.strip():
            raise ValueError("a settled check must reference its evidence")

    def to_json(self) -> dict[str, Any]:
        return {"schema": _SCHEMA, **asdict(self)}


def evaluate(
    claim: VerificationClaim, evidence: VerificationEvidence | None
) -> VerificationEvidence:
    """Award credit only to the same claim, leaving the original execution record intact."""
    if evidence is not None and claim.digest == evidence.claim_digest:
        return evidence
    return VerificationEvidence(
        claim.digest,
        "unverified",
        "",
        "no check result" if evidence is None else "check belongs to a different claim",
    )


@dataclass(frozen=True)
class VerificationFact:
    """One current host record. The reference may be read only through the host reader."""

    claim: VerificationClaim
    evidence: VerificationEvidence | None
    observation_ref: str | None = None

    @property
    def key(self) -> str:
        return json.dumps([self.claim.requirement_id, self.claim.condition_id])

    def progress(self, previous: Mapping[str, Any], readable: bool) -> dict[str, Any]:
        credit = evaluate(self.claim, self.evidence)
        available = readable or not self.observation_ref
        current = credit.claim_digest == previous.get("digest")
        repeated = current and credit.reference == previous.get("step")
        status = credit.status if available else "unverified"
        return {
            "digest": credit.claim_digest,
            "step": credit.reference,
            "status": status,
            "regressed": bool(
                current
                and status == "failed"
                and (previous.get("status") == "passed" or previous.get("regressed"))
            ),
            "ref": self.observation_ref if available and credit.reference else None,
            "unavailable": not available,
            "delivered": bool(repeated and previous.get("delivered")),
        }
