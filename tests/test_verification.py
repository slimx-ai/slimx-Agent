"""A result can be reused only for precisely the accepted condition."""

import json
from dataclasses import replace

import pytest

from slimx_agent.verification import VerificationClaim, VerificationEvidence, evaluate

CLAIM = VerificationClaim(
    "bill", "total", " Total is 9.", "r1", "expect-9", "invoice@abc", (("value", "9"), ("tax", "2"))
)


def test_one_pass_does_not_transfer_to_another_condition():
    settled = VerificationEvidence(CLAIM.digest, "passed", "step-1")
    restored = VerificationClaim.from_json(json.loads(json.dumps(CLAIM.to_json())))
    assert evaluate(restored, settled) == settled
    assert restored.wording == " Total is 9."
    assert evaluate(CLAIM, None).status == "unverified"
    for field, value in [
        ("condition_id", "other"),
        ("requirement_id", "refund"),
        ("wording", "Total is 9."),
        ("checker_id", "expect-10"),
        ("subject_id", "refund@abc"),
        ("inputs", (("value", "10"),)),
        ("revision", "r2"),
        ("mandatory", False),
    ]:
        other = replace(restored, **{field: value})
        assert evaluate(other, settled).status == "unverified"
    assert settled.status == "passed"


def test_invalid_or_incomplete_identity_is_refused():
    for changes in (
        {"schema": "v0"},
        {"inputs": []},
        {"extra": True},
        {"revision": ""},
        {"mandatory": "true"},
        {"inputs": {"": "r1"}},
    ):
        with pytest.raises(ValueError):
            VerificationClaim.from_json(CLAIM.to_json() | changes)
    with pytest.raises(ValueError):
        replace(CLAIM, inputs=(("a", "v1"), ("a", "v2")))
    for status, ref in [("passed", ""), ("settled", "id"), ("failed", None)]:
        with pytest.raises(ValueError):
            VerificationEvidence(CLAIM.digest, status, ref)


def test_documented_example_runs_offline(capsys):
    from examples.evidence_report import demonstrate

    demonstrate()
    rendered = capsys.readouterr().out
    assert "Held report. Saved notes." in rendered and "Verified report 43" in rendered
