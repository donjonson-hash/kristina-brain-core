"""Compare the shadow diagnostics with the existing gate and test evidence boundaries."""
from dataclasses import replace

import pytest

from kristina_brain.autonomy import DecisionEngine
from kristina_brain.disclosure import Observation, diagnose, group_windows


@pytest.mark.parametrize(("alone", "best", "cause"), [
    (0.58, 0.9, "absolute"), (0.2, 0.2, "relative"), (0.58, 0.58, "both"),
    (0.57999, 0.58, "neither"), (0.0, 0.0, "relative"),
])
def test_space_boundaries_and_prior_gates(alone, best, cause):
    desires = {"talk": 0.0, "share": best, "ask": 0.0, "be_alone": alone}
    blocked = DecisionEngine().decide(desires).reason == "wants_space"
    gate = diagnose(desires, "wants_space" if blocked else "")
    assert gate.conflict is False and gate.cause == cause
    assert gate.absolute_margin == pytest.approx(alone - 0.58)
    assert gate.relative_margin == pytest.approx(alone - best)
    assert diagnose(desires, "" if blocked else "wants_space").conflict is True
    for reason in (None, "quiet_hours", "user_requested_space"):
        assert diagnose(desires, reason).conflict is None


def test_missing_desires_never_receive_defaults():
    for missing in (None, {}, {"be_alone": 0.9, "share": 0.1}):
        report = diagnose(missing, "wants_space")
        assert report.absolute_margin is report.relative_margin is report.conflict is None
        assert report.cause == "unknown"
    for invalid in (-0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            diagnose({"share": invalid, "talk": 0.2, "ask": 0.8, "be_alone": 0.5}, "")


def test_polling_does_not_inflate_denominator_or_turn_contact_into_disclosure():
    blocked = Observation("a", "day1", "dream", silence_reason="wants_space")
    checks = [blocked] * 5 + [replace(blocked, replied=True), replace(blocked, window_id="day2"),
                              Observation("b", "day1", "dream", delivered=True),
                              Observation("a", "day1", "draft", replied=True)]
    result = group_windows(reversed(checks))
    assert [w.status for w in result] == ["unknown", "censored", "censored", "delivered_only"]
    assert result[1].checks == 6 and result[1].replied
    assert result[1].delivered is None and result[1].opportunities == 0


def test_only_direct_evidence_can_support_a_choice():
    row = Observation("a", "day1", "dream")
    offered = replace(row, opportunity=True)
    declined = replace(offered, choice="withhold")
    delivery = replace(row, delivered=True)
    error = replace(row, error=True)
    assert group_windows([error])[0].status == "error"
    assert group_windows([offered])[0].status == "undecided"
    assert group_windows([declined])[0].status == "withheld"
    for rows in ([replace(row, choice="withhold"), offered], [declined, delivery],
                 [replace(declined, silence_reason="wants_space")], [declined, replace(offered, choice="share")]):
        assert group_windows(rows)[0].status == "ambiguous"
    failure = replace(offered, choice="share", delivered=False, error=True)
    attempt, = group_windows([failure])
    assert attempt.status == "shared" and attempt.delivered is False and attempt.errors == 1
    retry, = group_windows([failure, delivery])
    assert retry.status == "shared" and retry.delivered and retry.errors == 1
    with pytest.raises(ValueError):
        replace(row, opportunity=1)
