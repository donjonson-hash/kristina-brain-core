"""Questions emerge from private contrasts, not an instruction to say something."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.self_inquiry import Tick, replay
from kristina_brain.value_discovery import Rule

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_inquiry.py"))
OWNER, day = DEMO["OWNER"], DEMO["day"]
ROWS = DEMO["history"]()
TICKS = tuple(Tick(day(i) + timedelta(hours=12), "free") for i in range(1, 9))


def run(history=ROWS, ticks=TICKS):
    return replay(OWNER, history, ticks=ticks)


def test_private_questions_follow_the_evidence_and_never_claim_a_cause():
    first, second, third, last = DEMO["experiment"]()
    assert all(r.study == OWNER for r in (first, second, third, last))
    assert [r.state for r in (first, second, third, last)] == ["ambiguous", "untested", "supported", "challenged"]
    assert first.question.kind == "distinguish" and len(first.question.contrasts) == 3
    assert {r.event for r in first.question.grounds} == {"event-1", "event-2", "event-3"}
    assert second.question.kind == "tradeoff"
    assert second.question.focus == (Rule("start_by", "role", 1),)
    assert {r.field for _, r in second.question.contrasts} == {"company", "minutes_left"}
    ground, = second.question.grounds
    assert (ground.event, ground.version, ground.basis) == ("event-4", 1, "note-4")
    assert not ground.preferred_actual  # A retrospective preference is not a performed action.
    assert third.question is None and third.pending == second.question
    assert last.question.kind == "exception" and last.pending == last.question
    assert [r.event for r in last.question.grounds] == ["event-6"]
    assert len(last.accounts[0].supporting) == 5 and len(last.accounts[0].opposing) == 1


def test_compulsion_unknown_judgments_or_one_context_are_insufficient():
    assert run(ROWS[:2]) == ()
    for flag in (None, False):
        assert run([replace(row, case=replace(row.case, free=flag)) for row in ROWS]) == ()
    assert run([replace(row, position=Position(None)) for row in ROWS]) == ()
    assert run([replace(row, case=replace(row.case, context="one")) for row in ROWS]) == ()


@pytest.mark.parametrize("origin", ["cue", "prompt", None])
def test_an_external_or_unverified_transition_cannot_be_relabelled_by_waiting(origin):
    ticks = (replace(TICKS[2], trigger=origin), *TICKS[3:])
    entries = run(ROWS[:3], ticks)
    assert len(entries) == 1 and entries[0].state == "ambiguous"
    assert entries[0].question is None and entries[0].pending is None
    assert all(e.question is None for e in run(ticks=[replace(t, trigger=origin) for t in TICKS]))


def test_duplicate_ticks_and_repeated_memory_are_idempotent():
    assert run() == run(reversed(ROWS * 3), reversed(TICKS * 2))
    assert run() == run(ticks=(*TICKS, Tick(day(3650), "free")))
    with pytest.raises(ValueError):
        run(ticks=(*TICKS, replace(TICKS[2], trigger="prompt")))


def test_a_late_observation_cannot_supply_an_earlier_contrast():
    late = replace(ROWS[3], known_at=TICKS[3].at)
    rows = (*ROWS[:3], late)
    assert run(rows, TICKS[:4]) == run(ROWS[:3], TICKS[:4])
    first, later = run(rows)
    assert later.revised and later.state == "untested"
    assert later.pending is None and first.question.kind == "distinguish"


def test_withdrawal_replaces_the_old_memory_without_rewriting_its_question():
    original = ROWS[3]
    withdrawn = replace(original, version=2, at=day(5), known_at=TICKS[4].at,
                        basis="reconsidered", position=Position(None))
    rows = (*ROWS[:4], withdrawn)
    first, contrast = run(rows, TICKS[:5])
    assert (first, contrast) == run(ROWS[:4])
    reopened = run(rows)[-1]
    assert reopened.revised and reopened.state == "ambiguous"
    assert reopened.question.kind == "distinguish"
    assert original.key not in {r.event for r in reopened.question.grounds}
    assert contrast.question.grounds[0].version == 1


def test_unique_rule_needs_independent_transfer_without_an_earlier_contrast():
    untested, tested = run(ROWS[:5], TICKS[3:])
    assert untested.state == "untested" and untested.question is None
    assert tested.question.kind == "pattern"
    assert set(r.context for r in tested.question.grounds) == {
        "writing", "walking", "visiting", "lesson", "rehearsal",
    }


def test_mixed_owners_synthetic_status_and_future_information():
    other = replace(ROWS[0], case=replace(ROWS[0].case, act=replace(ROWS[0].case.act, synthetic=False)))
    with pytest.raises(ValueError):
        run([other])
    with pytest.raises(ValueError):
        replay(replace(OWNER, observer="other"), ROWS, ticks=TICKS)
    future = replace(other, known_at=day(50))
    assert run([*ROWS, future]) == run()
