"""Counterfactuals for priority formation. A proposal, a result and a value are different data."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.value_learning import Effect, Review, Tradeoff, derive

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "value_learning.py"))
TARGET, START, EFFECTS = DEMO["TARGET"], DEMO["START"], DEMO["EFFECTS"]
FIRST, SECOND, REVISED, LAST = DEMO["history"]()


def snapshot(rows, *, hour=6, effects=EFFECTS, cost=0.35):
    return derive(TARGET, rows, effects=effects, expected_cost=cost,
                  version=1, basis="target-view", known_at=START + timedelta(hours=hour))


def weights(result):
    return {p.goal: p.weight for p in result.perspective.priorities}


def test_same_event_and_affect_new_priorities_change_its_valuation():
    runs = DEMO["experiment"]()
    assert [weights(s)["truth"] for s, _ in runs] == [0.75, 0.5, 0.25]
    assert [r.personal_value for _, r in runs] == pytest.approx([0.6, 0.2, -0.2])
    assert [r.reason for _, r in runs] == ["within_limit", "too_costly", "opposed"]
    assert len({r.valence for _, r in runs}) == len({r.action for _, r in runs}) == 1
    assert all(len(s.evidence) == 2 for s, _ in runs)


def test_no_evidence_is_not_equal_support_and_compulsion_is_not_endorsement():
    for row in (replace(FIRST, position=Position(None)),
                replace(FIRST, position=Position(frozenset({"speak_up", "leave"}))),
                replace(FIRST, tradeoff=replace(FIRST.tradeoff, free_choice=False)),
                replace(FIRST, tradeoff=replace(FIRST.tradeoff, free_choice=None))):
        result = snapshot([row])
        assert not result.supported_goals and not weights(result)
        assert result.status == "incomplete"
    assert not weights(snapshot([]))
    tie = snapshot([FIRST, SECOND, REVISED])
    assert weights(tie) == {"truth": 0.5, "safety": 0.5} and tie.status == "estimated"


def test_latest_known_review_only_retraction_and_no_time_decay():
    rows = [FIRST, SECOND, REVISED, LAST]
    assert snapshot(rows, hour=2) == snapshot(rows[:2], hour=2)
    assert snapshot(rows, hour=4) == snapshot(rows[:3], hour=4)
    assert snapshot(rows) == snapshot(reversed(rows * 5))
    assert weights(snapshot(rows, hour=24 * 3650)) == weights(snapshot(rows))
    delayed = replace(REVISED, known_at=START + timedelta(hours=8))
    assert snapshot([FIRST, delayed]) == snapshot([FIRST])
    withdrawn = replace(REVISED, position=Position(None))
    assert weights(snapshot([FIRST, withdrawn])) == {}
    assert weights(snapshot([FIRST, SECOND, withdrawn])) == weights(snapshot([SECOND]))


def test_action_alone_does_not_determine_an_endorsement():
    # The second act protected safety, but the later review favours the forgone alternative.
    assert FIRST.tradeoff.protected != SECOND.tradeoff.protected
    assert weights(snapshot([FIRST])) == weights(snapshot([SECOND]))
    assert snapshot([SECOND]).supported_goals == {"truth"}
    reversed_review = replace(SECOND, position=Position(frozenset({"wait"})))
    assert weights(snapshot([reversed_review]))["truth"] == pytest.approx(1 / 3)


def test_cannot_reuse_a_basis_change_the_fact_or_skip_a_revision():
    for invalid in (replace(REVISED, version=3), replace(REVISED, basis=FIRST.basis),
                    replace(REVISED, at=FIRST.at), replace(REVISED, tradeoff=replace(FIRST.tradeoff, protected="other")),
                    replace(SECOND, basis=FIRST.basis), replace(SECOND, basis="target-view"),
                    replace(FIRST, position=Position(None))):
        with pytest.raises(ValueError):
            snapshot([FIRST, invalid])
    with pytest.raises(ValueError):
        snapshot([LAST])
    with pytest.raises(ValueError):
        replace(FIRST, known_at=FIRST.at - timedelta(seconds=1))
    with pytest.raises(ValueError):
        replace(FIRST, position=Position(frozenset({"unavailable"})))


def test_only_the_actor_can_supply_comparisons_and_no_feedback_from_the_decision():
    with pytest.raises(ValueError):
        replace(FIRST, author="investigator")
    with pytest.raises(ValueError):
        snapshot([DEMO["experiment"]()[0][1]])
    with pytest.raises(ValueError):
        snapshot([snapshot([FIRST]).perspective])
    old = FIRST.tradeoff.act
    for invalid in (replace(old, synthetic=False), replace(old, event=replace(old.event, scope="other")),
                    replace(old, event=replace(old.event, event_id=TARGET.event.event_id)),
                    replace(old, event=replace(old.event, at=START))):
        at = START + timedelta(hours=1)
        row = replace(FIRST, tradeoff=replace(FIRST.tradeoff, act=invalid), at=at, known_at=at)
        with pytest.raises(ValueError):
            snapshot([row])
    with pytest.raises(ValueError):
        snapshot([FIRST], effects=snapshot([FIRST]).perspective.priorities)


def test_unseen_concerns_survive_outside_the_current_menu_and_cycles_do_not_force_a_ranking():
    def comparison(i, winner, loser):
        event = replace(FIRST.tradeoff.act.event, event_id=f"old-{i}")
        act = replace(FIRST.tradeoff.act, event=event)
        trade = Tradeoff(act, "leave", winner, loser, True)
        return Review(trade, act.observer, 1, f"review-{i}", FIRST.at, FIRST.known_at, FIRST.position)

    effects = (*EFFECTS, Effect("private_time", -1, None, None))
    a = comparison(1, "truth", "safety")
    b = comparison(2, "safety", "private_time")
    c = comparison(3, "private_time", "truth")
    assert snapshot([a, c]).supported_goals == {"truth", "private_time"}
    assert snapshot([a, b], effects=effects).status == "incomplete"
    cycle = snapshot([a, b, c], effects=effects)
    assert cycle.status == "conflict" and not weights(cycle)
    transitive = snapshot([a, b, comparison(4, "truth", "private_time")], effects=effects)
    w = weights(transitive)
    assert sum(w.values()) == pytest.approx(1)
    assert w["truth"] > w["safety"] > w["private_time"]


def test_changing_the_expected_outcome_does_not_train_priorities():
    base = snapshot([FIRST, SECOND])
    changed = tuple(replace(item, past=-1, future=-1, limit=0) for item in reversed(EFFECTS))
    assert weights(base) == weights(snapshot([FIRST, SECOND], effects=changed, cost=1))


def test_a_different_counterparty_in_the_same_scope_cannot_replace_the_target_or_owner():
    prior = replace(FIRST.tradeoff.act, recipient="other")
    cross = replace(FIRST, tradeoff=replace(FIRST.tradeoff, act=prior))
    updated = snapshot([cross, SECOND])
    assert weights(updated) == weights(snapshot([FIRST, SECOND]))
    assert updated.perspective.action == TARGET
    assert updated.perspective.author == TARGET.observer
    foreign = replace(prior, observer="another_actor")
    with pytest.raises(ValueError):
        snapshot([replace(cross, tradeoff=replace(cross.tradeoff, act=foreign), author=foreign.observer)])
