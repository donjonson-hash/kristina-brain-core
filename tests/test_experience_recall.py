"""Retrieval is not training. Only actual retained outcomes can be counterexamples."""
from copy import deepcopy

from kristina_brain.experience_recall import experience_candidates
from kristina_brain.scene import Row


def _event(key: str, revision: int, outcome: str) -> Row:
    return {
        "key": key, "source_event_id": f"open-{revision}", "source_revision": revision - 1,
        "outcome_event_id": f"result-{revision}", "outcome_revision": revision,
        "outcome_origin": {"kind": "observed", "source_id": f"origin-{revision}"}, "outcome": outcome,
    }


def test_nearest_opposite_keeps_its_own_evidence_and_does_not_retrain() -> None:
    state: Row = {
        "history": [
            _event("a", 2, "did_not_occur"), _event("a", 4, "did_not_occur"),
            _event("a", 6, "occurred"), _event("b", 8, "did_not_occur"),
            _event("a", 10, "occurred"), _event("a", 12, "withdrawn"),
        ],
        # One older success of b is no longer in the retained evidence.
        "beliefs": {k: {"positive": n, "negative": n, "probability": 0.5} for k, n in (("a", 2), ("b", 1))},
    }
    before = deepcopy(state)
    both = list(experience_candidates(state, automatic=True))
    assert [r["revision"] for r in both] == [10, 8, 4]
    assert both[2]["source_event_id"] == "open-4"
    assert both[2]["outcome_origin"] == {"kind": "observed", "source_id": "origin-4"}
    assert both[2]["outcome"] == "did_not_occur"
    assert list(experience_candidates(state, automatic=True, include_counterexamples=False)) == both[:2]
    both[2]["belief"]["positive"] = 0
    both[2]["outcome_origin"].clear()
    assert state == before
    assert both[0]["belief"]["positive"] == 2


def test_unreviewed_evidence_only_visible_as_marked_history() -> None:
    state: Row = {
        "require_observation_source": True,
        "pending": [{"key": "b", "source_event_id": "ask", "source_revision": 5, "expectation_id": "p",
                     "source_origin": {"kind": "reported", "source_id": "source-5"}, "prediction": 0.6}],
        "history": [_event("a", 2, "occurred"), _event("a", 4, "did_not_occur")],
        "beliefs": {"a": {"positive": 1, "negative": 1, "probability": 0.5}},
        "goals": {"history": [{"event_id": "choice", "revision": 6}],
                  "active": {"metric": "practice", "keys": ["a"], "goal_id": "g", "phase": "active",
                             "evidence": ["result-2"], "first_step": "do-it"}},
    }
    assert not list(experience_candidates(state, automatic=True))
    explicit = list(experience_candidates(state, automatic=False))
    assert [r["event_id"] for r in explicit] == ["ask", "result-4", "result-2"]
    assert all(r["review_required"] for r in explicit)
    state["checked_outcomes"] = True
    checked = list(experience_candidates(state, automatic=True))
    assert checked[0]["source_origin"]["kind"] == "reported"
    assert checked[-1]["zone"] == "goal" and checked[-1]["evidence"] == ["result-2"]
    assert "first_step" not in checked[-1]
    assert all("review_required" not in r for r in checked)
