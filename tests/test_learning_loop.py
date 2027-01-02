"""Tests of the learning loop: no knowledge, lesson, application, outcome, experience, request, sleep."""
from __future__ import annotations

import json

import pytest

from kristina_brain.connected_history import initial_fast_state
from kristina_brain.homeostasis import EpistemicPriorEngine
from kristina_brain.learning_loop import (
    LESSON_LANGUAGE_V1,
    OUTCOME_CORRECT,
    OUTCOME_REFRAINED,
    OUTCOME_UNKNOWN_SIGNS,
    OUTCOME_UNVERIFIED,
    OUTCOME_WRONG,
    RULE_KEY,
    LearningLoop,
    SignLanguage,
)
from kristina_brain.learning_situation import LearningSituation
from kristina_brain.lesson_language import (
    ALL_COMBOS,
    ALL_SIGNS,
    TEACHING_COMBOS,
    TEST_COMBOS,
    message,
    reference_meaning,
    teaching_material,
)

UNKNOWN = ("зет", "на", "бун")
NEW = TEST_COMBOS[0]


def first_lesson() -> dict[str, str]:
    """Three signs of one teaching combination, without the rule (teacher's initiative)."""
    return {"signs": {s: ALL_SIGNS[s] for s in ("тар", "на", "бун")}}


def test_nothing_acquired_cannot_answer_and_need_stays_closed() -> None:
    loop = LearningLoop()
    rec = loop.apply(" ".join(UNKNOWN), expected="ваза — на поверхности — полка")
    assert rec["outcome"] == OUTCOME_UNKNOWN_SIGNS
    assert rec["unknown_signs"] == list(UNKNOWN)
    assert rec["answer"] is None
    assert rec["need_opened"] is False
    assert rec["need_open"] is False
    assert loop.attempts() == 0
    assert loop.success_rate() == 0.0
    assert loop.confirmed() is False


def test_first_lesson_is_teacher_initiative_and_failure_opens_need() -> None:
    loop = LearningLoop()
    report = loop.learn(first_lesson(), at="t0")
    assert report["initiative"] == "teacher"
    assert report["requested_by_need"] is False
    assert report["rule_given"] is False
    assert loop.acquired_count == 3
    rec = loop.apply(" ".join(UNKNOWN))
    assert rec["outcome"] == OUTCOME_UNKNOWN_SIGNS
    assert rec["unknown_signs"] == ["зет"]
    assert rec["need_opened"] is True
    assert loop.need_is_open() is True
    assert loop.attempts() == 0  # an unparsed message is not a scored attempt


def test_request_wins_when_lesson_is_available() -> None:
    loop = LearningLoop()
    loop.learn(first_lesson())
    loop.apply(" ".join(UNKNOWN))
    decision = loop.choose(lesson_available=True, helper_available=True)
    nets = {o["kind"]: o["net"] for o in decision["options"]}
    assert nets["learn_new"] == pytest.approx(0.725, abs=1e-6)
    assert nets["ask_helper"] == pytest.approx(0.0625, abs=1e-6)
    assert nets["do_other"] == pytest.approx(0.0045, abs=1e-6)
    apply_skill = next(o for o in decision["options"] if o["kind"] == "apply_skill")
    assert apply_skill["eligible"] is False
    assert decision["learn_new_factor"] == pytest.approx(0.625, abs=1e-9)
    assert decision["wish_score"] == pytest.approx(0.56, abs=1e-9)
    assert decision["chosen"] == "learn_new"
    assert loop.pending_request is True


def test_helper_is_asked_when_no_lesson_is_available() -> None:
    loop = LearningLoop()
    loop.learn(first_lesson())
    loop.apply(" ".join(UNKNOWN))
    decision = loop.choose(lesson_available=False, helper_available=True)
    assert decision["chosen"] == "ask_helper"
    assert loop.pending_request is False


def test_pause_only_when_nothing_is_worth_its_cost() -> None:
    loop = LearningLoop()
    decision = loop.choose(lesson_available=False, helper_available=False)
    assert decision["chosen"] == "do_other"  # net = 0.5 * familiar - 0.02 > 0 at the starting mood
    quiet = loop.choose(lesson_available=False, helper_available=False, mood={"happiness": 0.0})
    assert quiet["chosen"] == "pause"
    assert quiet["reason"] == "cost_or_preference"


@pytest.mark.parametrize("with_rule", [False, True])
@pytest.mark.parametrize("need_open", [False, True])
@pytest.mark.parametrize("count", [1, 3, 8])
def test_evaluation_matches_learning_situation(count: int, need_open: bool, with_rule: bool) -> None:
    signs = dict(list(ALL_SIGNS.items())[:count])
    loop = LearningLoop()
    loop.learn({"signs": signs, "rule": LESSON_LANGUAGE_V1.rule if with_rule else None})
    if need_open:
        loop.apply(" ".join(UNKNOWN))
    mine = loop.evaluate(lesson_available=True, helper_available=True)
    theirs = LearningSituation(initial_fast_state())
    if need_open:
        theirs.need = {"id": "need-x", "section": "lesson-language", "resolved": False}
    reference = theirs.thought_stage(
        new_material_available=True,
        has_acquired_skill=with_rule,
        helper_available=True,
        acquired_count=loop.acquired_count,
    )
    assert mine["need_open"] is need_open
    assert mine["wish_score"] == pytest.approx(reference["wish_score"], abs=1e-9)
    for option, expected in zip(mine["options"], reference["options"], strict=True):
        assert option["kind"] == expected["kind"]
        assert option["eligible"] is expected["eligible"]
        if expected["eligible"]:
            assert option["benefit"] == pytest.approx(expected["benefit"], abs=1e-9)
            assert option["net"] == pytest.approx(expected["net"], abs=1e-9)
            assert option["cost"] == expected["nominal"]


def test_lesson_by_request_then_success_closes_need_and_competence_confirms() -> None:
    loop = LearningLoop()
    loop.learn(first_lesson())
    loop.apply(" ".join(UNKNOWN))
    loop.choose(lesson_available=True, helper_available=True)
    report = loop.learn(teaching_material())
    assert report["initiative"] == "need"
    assert report["requested_by_need"] is True
    assert report["rule_given"] is True
    assert loop.acquired_count == 8
    assert loop.status()["has_rule"] is True
    assert loop.pending_request is False
    first = loop.apply(message(NEW), expected=reference_meaning(NEW))
    assert first["outcome"] == OUTCOME_CORRECT
    assert first["answer"] == reference_meaning(NEW) == "кувшин — на поверхности — ящик"
    assert first["need_closed"] is True
    assert loop.need["resolved_by"] == "confirm_competence"
    assert first["attempts"] == 1
    assert first["confirmed"] is False
    second = loop.apply(message(TEST_COMBOS[1]), expected=reference_meaning(TEST_COMBOS[1]))
    third = loop.apply(message(TEST_COMBOS[2]), expected=reference_meaning(TEST_COMBOS[2]))
    assert second["confirmed"] is False
    assert third["confirmed"] is True
    assert loop.success_rate() == 1.0
    assert loop.confirmed() is True


@pytest.mark.parametrize(("failures", "expected_attempt"), [(0, 3), (1, 3), (2, 5)])
def test_competence_confirmation_with_failures(failures: int, expected_attempt: int) -> None:
    loop = LearningLoop()
    loop.learn(teaching_material())
    confirmed_at = None
    for index, combo in enumerate(TEST_COMBOS[:8]):
        expected = "неверно" if index < failures else reference_meaning(combo)
        rec = loop.apply(message(combo), expected=expected)
        if rec["confirmed"] and confirmed_at is None:
            confirmed_at = rec["attempts"]
    assert confirmed_at == expected_attempt


def test_unverified_attempt_is_not_scored() -> None:
    loop = LearningLoop()
    loop.learn(teaching_material())
    rec = loop.apply(message(NEW))
    assert rec["outcome"] == OUTCOME_UNVERIFIED
    assert rec["answer"] == reference_meaning(NEW)
    assert loop.attempts() == 0
    assert rec["need_open"] is False


def test_wrong_answer_counts_as_failure_and_reopens_need() -> None:
    loop = LearningLoop()
    loop.learn(teaching_material())
    rec = loop.apply(message(NEW), expected="лента — внутри — ящик")
    assert rec["outcome"] == OUTCOME_WRONG
    assert rec["answer"] == reference_meaning(NEW)
    assert loop.attempts() == 1
    assert loop.success_rate() == 0.0
    assert rec["need_opened"] is True
    assert loop.need["failed_kind"] == OUTCOME_WRONG


def test_signs_without_rule_refrain_and_open_need() -> None:
    loop = LearningLoop()
    loop.learn({"signs": dict(ALL_SIGNS)})
    rec = loop.apply(message(NEW), expected=reference_meaning(NEW))
    assert rec["outcome"] == OUTCOME_REFRAINED
    assert rec["answer"] is None
    assert loop.acquired_count == 8
    assert rec["need_opened"] is True
    assert loop.attempts() == 0
    assert loop.apply("тар на", expected="x")["outcome"] == OUTCOME_REFRAINED


def test_mood_after_measures_value_from_experience() -> None:
    loop = LearningLoop()
    loop.learn(teaching_material())
    after = {**initial_fast_state(), "energy": 0.68, "happiness": 0.75, "irritation": 0.22, "anxiety": 0.18}
    rec = loop.apply(message(NEW), expected=reference_meaning(NEW), mood_after=after)
    assert rec["effect"]["value"] > 0
    assert loop.status()["value_from_experience"] == rec["effect"]["value"]


def test_state_round_trip_preserves_behaviour() -> None:
    loop = LearningLoop()
    loop.learn(first_lesson())
    loop.apply(" ".join(UNKNOWN))
    loop.choose(lesson_available=True, helper_available=True)
    loop.learn(teaching_material())
    loop.apply(message(NEW), expected=reference_meaning(NEW))
    raw = json.loads(json.dumps(loop.to_state(), ensure_ascii=False))
    restored = LearningLoop.from_state(raw)
    assert restored.status() == loop.status()
    combo = TEST_COMBOS[1]
    mine = loop.apply(message(combo), expected=reference_meaning(combo))
    assert restored.apply(message(combo), expected=reference_meaning(combo)) == mine
    again = loop.choose(lesson_available=True, helper_available=True)
    assert restored.choose(lesson_available=True, helper_available=True) == again


def test_state_rejects_other_version_or_language() -> None:
    raw = LearningLoop().to_state()
    raw["version"] = "other"
    with pytest.raises(ValueError, match="version"):
        LearningLoop.from_state(raw)
    other = SignLanguage(name="other.v1", slots=("a",), signs={"а": "яблоко"}, rule="r", teaching=(("а",),))
    with pytest.raises(ValueError, match="language"):
        LearningLoop(language=other).load_state(LearningLoop().to_state())


def test_sleep_matches_prior_retention() -> None:
    loop = LearningLoop()
    loop.learn(teaching_material())
    prior_engine = EpistemicPriorEngine()
    prior = prior_engine.register_prior("p", authority_trust=0.75)
    first = loop.sleep()
    prior_engine.consolidate_and_prune(rem_completed=True)
    assert len(first["retention"]) == 9  # eight signs and the rule
    assert all(v == pytest.approx(0.6) for v in first["retention"].values())
    assert prior.retention == pytest.approx(0.6)
    second = loop.sleep()
    prior_engine.consolidate_and_prune(rem_completed=True)
    assert all(v == pytest.approx(0.36) for v in second["retention"].values())
    assert prior.retention == pytest.approx(0.36)
    third = loop.sleep()
    assert len(third["archived"]) == 9
    assert third["retention"] == {}
    assert loop.acquired_count == 0
    assert loop.status()["has_rule"] is False
    assert loop.apply(message(NEW), expected=reference_meaning(NEW))["outcome"] == OUTCOME_UNKNOWN_SIGNS


def test_sleep_keeps_used_knowledge() -> None:
    loop = LearningLoop()
    loop.learn(teaching_material())
    loop.apply(message(NEW), expected=reference_meaning(NEW))
    report = loop.sleep()
    used = {"тар", "на", "вэр", RULE_KEY}
    assert all(report["retention"][k] == 1.0 for k in used)
    assert all(report["retention"][k] == pytest.approx(0.6) for k in set(report["retention"]) - used)
    assert loop.acquired_count == 8
    assert loop.status()["has_rule"] is True


def test_language_matches_lesson_language() -> None:
    lang = LESSON_LANGUAGE_V1
    assert lang.check() == {
        "signs_total": 8,
        "teaching_covers_every_sign": True,
        "teaching_messages_well_formed": True,
        "rule_present": True,
    }
    for combo in ALL_COMBOS:
        assert lang.parse(message(combo)) == combo
        assert lang.meaning(combo) == reference_meaning(combo)
    lesson = lang.lesson()
    assert lesson["signs"] == ALL_SIGNS
    assert lesson["rule"] == teaching_material()["rule"]
    assert [e["message"] for e in lesson["examples"]] == [message(c) for c in TEACHING_COMBOS]
    assert lang.parse("тар на") is None
    assert lang.parse("тар на бун плюс") is None


def test_signs_outside_alphabet_are_ignored_and_empty_lesson_rejected() -> None:
    loop = LearningLoop()
    report = loop.learn({"signs": {"зет": "ваза", "тар": "кувшин"}})
    assert report["ignored_signs"] == ["зет"]
    assert report["signs_saved"] == 1
    assert loop.acquired_count == 1
    with pytest.raises(ValueError, match="neither signs nor rule"):
        loop.learn({"signs": {"зет": "ваза"}})


def test_another_language_works() -> None:
    lang = SignLanguage(
        name="colors.v1",
        slots=("object", "color"),
        signs={"куб": "cube", "шар": "ball", "красный": "red", "синий": "blue"},
        rule="first the object, then its color",
        teaching=(("куб", "красный"), ("шар", "синий")),
    )
    loop = LearningLoop(language=lang)
    loop.learn(lang.lesson())
    assert loop.apply("шар красный", expected="ball — red")["outcome"] == OUTCOME_CORRECT
    assert loop.apply("шар зелёный", expected="ball — green")["outcome"] == OUTCOME_UNKNOWN_SIGNS
