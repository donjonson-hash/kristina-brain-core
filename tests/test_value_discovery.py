"""Discovery must precede validation, acknowledgement and any independent weight update."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.value_discovery import Recognition, Rule, discover, validate

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "value_discovery.py"))
OWNER, day = DEMO["OWNER"], DEMO["day"]
episode, option = DEMO["episode"], DEMO["option"]
ROWS = DEMO["history"]()
CUT = day(5) - timedelta(hours=1)


def fit(rows=ROWS):
    return discover(OWNER, rows, at=CUT)


def revise(row, choices, at):
    return replace(row, version=2, position=Position(choices), basis="later-" + row.key, at=at, known_at=at)


def test_joint_features_require_a_discriminating_case_and_a_later_transfer():
    ambiguous = discover(OWNER, ROWS, at=day(4))
    assert len(ambiguous.candidates) == 3 and ambiguous.rule is None
    assert validate(ambiguous, ROWS, at=day(6)).status == "ambiguous"
    frozen = fit()
    assert frozen.rule == Rule("start_by", "role", 1)
    assert frozen == fit(ROWS[:4]) == fit(reversed(ROWS * 3))
    assert validate(frozen, ROWS, at=ROWS[4].known_at).status == "untested"
    ok = validate(frozen, ROWS, at=day(6))
    assert ok.status == "supported" and ok.supporting == ("event-5",)
    assert not hasattr(ok, "weight")


def test_renaming_fields_and_actors_or_reversing_preference_does_not_bake_in_one_value():
    def rename(facts):
        return tuple(("feature" + str(i), "other_owner" if v == OWNER.observer else v)
                     for i, (_, v) in enumerate(facts))

    actor = replace(OWNER, observer="other_owner")
    renamed = []
    for row in ROWS:
        c = row.case
        case = replace(c, act=replace(c.act, observer=actor.observer), actual=rename(c.actual), other=rename(c.other))
        renamed.append(replace(row, case=case, author=actor.observer))
    assert discover(actor, renamed, at=CUT).rule == Rule("feature0", "role", 1)
    opposite = [replace(r, position=Position(frozenset({"b" if r.vote == 1 else "a"}))) for r in ROWS]
    assert fit(opposite).rule == Rule("start_by", "role", -1)
    numeric = [replace(r, position=Position(frozenset({"a" if dict(r.case.actual)["minutes_left"] >
                                                      dict(r.case.other)["minutes_left"] else "b"}))) for r in ROWS]
    assert Rule("minutes_left", "number", 1) in fit(numeric).candidates


def test_multiple_copies_one_context_and_missing_fields_do_not_single_out_a_rule():
    assert not fit([ROWS[0]] * 12).candidates
    assert not fit([replace(r, case=replace(r.case, context="same")) for r in ROWS]).candidates
    last = ROWS[3]
    sparse = replace(last, case=replace(last.case, actual=last.case.actual[:-1]))
    assert not fit([*ROWS[:3], sparse]).candidates
    for free in (False, None):
        forced = replace(last, case=replace(last.case, free=free))
        assert fit([*ROWS[:3], forced]).rule is None
    for choice in (None, frozenset({"a", "b"})):
        assert fit([*ROWS[:3], replace(last, position=Position(choice))]).rule is None


def test_no_validation_on_same_tick_reused_context_or_late_old_event():
    exact = discover(OWNER, ROWS, at=day(5))
    assert validate(exact, ROWS, at=day(6)).status == "untested"
    repeated = replace(ROWS[4], case=replace(ROWS[4].case, context=ROWS[0].case.context))
    assert validate(fit(), [*ROWS[:4], repeated], at=day(6)).status == "untested"
    late = replace(ROWS[3], known_at=day(5))
    log = (*ROWS[:3], late, ROWS[4])
    assert fit(log).rule is None
    assert validate(fit(log), log, at=day(6)).status == "revised"


def test_new_contradiction_survives_among_supports_and_a_retraction_removes_its_vote():
    extra = episode(6, "concert", option("editor", 20, 3), option("kristina", 50, 1), "a")
    rows = (*ROWS, extra)
    checked = validate(fit(), rows, at=day(7))
    assert checked.status == "challenged"
    assert checked.supporting == ("event-5",) and checked.opposing == ("event-6",)
    with pytest.raises(ValueError):
        Recognition(checked, "kristina", "schedule", "note", day(8))
    withdrawn = revise(extra, None, day(7))
    assert validate(fit(), [*rows, withdrawn], at=day(7)) == checked
    assert validate(fit(), [*rows, withdrawn], at=day(8)).status == "supported"


def test_revision_changes_later_discovery_without_rewriting_the_original():
    note = revise(ROWS[3], None, day(6))
    log = (*ROWS, note)
    assert fit(log) == fit()
    assert validate(fit(), log, at=day(7)).status == "revised"
    rebuilt = discover(OWNER, log[:4] + (note,), at=day(7))
    assert rebuilt.rule is None and len(rebuilt.candidates) == 3
    with pytest.raises(ValueError):
        discover(OWNER, [*ROWS, replace(note, case=replace(note.case, context="changed"))], at=day(7))


def test_ownership_and_evidence_cannot_be_substituted():
    r = ROWS[0]
    with pytest.raises(ValueError):
        replace(r, author="visitor")
    with pytest.raises(ValueError):
        replace(r, at=r.case.act.event.at)
    with pytest.raises(ValueError):
        replace(r, position=Position(frozenset({"not_available"})))
    for act in (replace(r.case.act, synthetic=False), replace(r.case.act, event=replace(r.case.act.event, scope="other"))):
        with pytest.raises(ValueError):
            fit([replace(r, case=replace(r.case, act=act))])
    for bad in (replace(r, basis=ROWS[1].basis), replace(r, version=3), replace(r, position=Position(None))):
        with pytest.raises(ValueError):
            fit([*ROWS, bad])


def test_only_fresh_evidence_after_recognition_can_change_the_stage_five_weight():
    check = validate(fit(), ROWS, at=day(6))
    for author, basis, when in (("visitor", "note", day(7)), ("kristina", "note", day(6)),
                                ("kristina", "note-5", day(7)), ("kristina", "note-1", day(7))):
        with pytest.raises(ValueError):
            Recognition(check, author, "schedule", basis, when)
    recognized = Recognition(check, "kristina", "schedule", "endorsement", day(6) + timedelta(hours=1))
    for earlier in ROWS:
        with pytest.raises(ValueError):
            recognized.as_review(earlier, competing_goal="spare_minutes", history=ROWS)
    learned = DEMO["next_choice"](recognized)
    assert [r.tradeoff.act.event.event_id for r in learned.evidence] == ["event-7"]
    assert {p.goal: p.weight for p in learned.perspective.priorities} == {"schedule": 2 / 3, "spare_minutes": 1 / 3}
    fresh = episode(7, "travel", option("kristina", 1, 1), option("driver", 90, 1), "b")
    assert recognized.as_review(fresh, competing_goal="rest", history=ROWS).supported_goal == "rest"
    assert recognized.as_review(revise(fresh, None, day(8)), competing_goal="rest", history=ROWS).supported_goal is None
    with pytest.raises(ValueError):
        recognized.as_review(replace(fresh, basis="note-5"), competing_goal="rest", history=ROWS)


def test_a_tied_field_is_not_a_counterexample_to_an_alternative_explanation():
    equal_free_time = episode(4, "lesson", option("teacher", 40, 0), option("kristina", 40, 5), "b")
    tied = fit([*ROWS[:3], equal_free_time])
    assert tied.rule is None
    assert {r.field for r in tied.candidates} == {"start_by", "minutes_left"}


def test_replay_before_endorsement_and_before_later_use():
    ambiguous = discover(OWNER, ROWS, at=day(4))
    with pytest.raises(ValueError):
        validate(replace(ambiguous, candidates=(fit().rule,)), ROWS, at=day(6))
    checked = validate(fit(), ROWS, at=day(6))
    when = day(6) + timedelta(minutes=1)
    with pytest.raises(ValueError):
        Recognition(replace(checked, supporting=("fake",)), "kristina", "time", "own", when)
    accepted = Recognition(checked, "kristina", "time", "own", when)
    counter = episode(6, "dinner", option("friend", 20, 3), option("kristina", 50, 1), "a")
    fresh = episode(7, "travel", option("kristina", 15, 2), option("friend", 50, 1), "a")
    with pytest.raises(ValueError):
        accepted.as_review(fresh, competing_goal="rest", history=(*ROWS, counter))
    delayed = replace(counter, known_at=day(8))
    vote = accepted.as_review(fresh, competing_goal="rest", history=(*ROWS, delayed))
    assert vote.supported_goal == "time"
    assert checked.status == "supported"
