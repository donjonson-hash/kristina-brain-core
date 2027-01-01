"""Тесты новых модулей линии «обучение с учителем».

Покрывают: учебный язык, носитель усвоения, исполнитель навыка, учителя
(включая запрет передачи проверочного материала), каналы усвоения и ситуацию
выбора обучения. Все тесты локальные, без сети и без LLM.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.acquired_vocab import (  # noqa: E402
    SOURCE_ANSWER,
    SOURCE_LESSON,
    AcquiredVocab,
)
from kristina_brain.acquisition import (  # noqa: E402
    SOURCE_SELF_OBSERVED,
    SOURCE_TEACHER_TEXT,
    SelfAcquirer,
    acquire_from_teacher_text,
    parse_teacher_text,
)
from kristina_brain.learning_situation import (  # noqa: E402
    ACTION_LABEL,
    COST,
    LearningSituation,
)
from kristina_brain.lesson_language import (  # noqa: E402
    ALL_COMBOS,
    ALL_SIGNS,
    PLACES,
    RELATIONS,
    SUBJECTS,
    TEACHING_COMBOS,
    TEST_COMBOS,
    check_constraints,
    message,
    parse_message,
    reference_meaning,
    teaching_material,
)
from kristina_brain.skill_executor import (  # noqa: E402
    OUTCOME_CORRECT,
    OUTCOME_REFRAINED,
    OUTCOME_UNKNOWN_SIGNS,
    OUTCOME_WRONG,
    evaluate,
    execute,
)
from kristina_brain.teacher import (  # noqa: E402
    DeterministicTeacher,
    TeacherLeakError,
    build_lesson_text,
)


# --- учебный язык ------------------------------------------------------------
def test_lesson_language_constraints_hold() -> None:
    c = check_constraints()
    assert c["signs_total"] == 8
    assert c["combos_total"] == 18
    assert c["combos_teaching"] == 6
    assert c["combos_test"] == 12
    assert c["all_signs_present_in_teaching"] is True
    assert c["no_test_message_in_teaching"] is True
    assert c["disjoint_partition"] is True
    assert c["partition_sizes_sum"] is True


def test_lesson_language_signs_are_eight_and_partitioned() -> None:
    assert len(SUBJECTS) == 3 and len(PLACES) == 3 and len(RELATIONS) == 2
    assert len(ALL_SIGNS) == 8
    assert set(SUBJECTS).isdisjoint(PLACES)
    assert set(SUBJECTS).isdisjoint(RELATIONS)
    assert set(PLACES).isdisjoint(RELATIONS)


def test_message_and_reference_and_parse_roundtrip() -> None:
    for combo in ALL_COMBOS:
        msg = message(combo)
        assert parse_message(msg) == combo
        assert reference_meaning(combo).count("—") == 2
    assert parse_message("два слова") is None


def test_teaching_material_contains_no_test_message() -> None:
    mat = teaching_material()
    blob = str(mat)
    for combo in TEST_COMBOS:
        assert message(combo) not in blob


# --- носитель усвоения -------------------------------------------------------
def test_apply_lesson_saves_signs_and_rule_with_provenance() -> None:
    v = AcquiredVocab()
    rep = v.apply_lesson(teaching_material(), lesson_id="L1", at="2026-12-30T00:00:00+00:00")
    assert rep["signs_saved"] == 8 and rep["rule_saved"] is True
    assert v.has_rule() is True
    assert v.rule_source == SOURCE_LESSON
    assert v.entries["тар"]["source"] == SOURCE_LESSON
    assert v.lookup("тар") == "кувшин"
    assert v.lookup("неизвестный") is None


def test_apply_answers_only_saves_answers_but_not_rule() -> None:
    v = AcquiredVocab()
    answers = {message(c): reference_meaning(c) for c in TEACHING_COMBOS}
    rep = v.apply_answers_only(answers, lesson_id="L2", at="2026-12-30T00:00:00+00:00")
    assert rep["answers_saved"] == 6 and rep["rule_saved"] is False
    assert v.has_rule() is False
    assert v.entries[message(TEACHING_COMBOS[0])]["source"] == SOURCE_ANSWER


def test_state_roundtrip_survives_restart() -> None:
    v = AcquiredVocab()
    v.apply_lesson(teaching_material(), lesson_id="L3", at="2026-12-30T00:00:00+00:00")
    saved = v.to_state()
    restored = AcquiredVocab()
    assert restored.load_state(saved) is True
    assert restored.lookup("тар") == "кувшин"
    assert restored.has_rule() is True
    assert restored.lesson_id == "L3"


def test_hide_and_restore_acquired() -> None:
    v = AcquiredVocab()
    v.apply_lesson(teaching_material(), lesson_id="L4", at="2026-12-30T00:00:00+00:00")
    assert v.hide_acquired() is True
    assert v.is_hidden is True
    assert v.lookup("тар") is None and v.has_rule() is False
    assert v.hide_acquired() is False          # повторное скрытие невозможно
    assert v.restore_acquired() is True
    assert v.lookup("тар") == "кувшин" and v.has_rule() is True
    assert v.restore_acquired() is False       # возвращать нечего


def test_load_state_rejects_invalid_payload() -> None:
    v = AcquiredVocab()
    assert v.load_state({"no_entries": 1}) is False
    assert v.load_state("строка") is False


# --- исполнитель навыка ------------------------------------------------------
def test_executor_correct_on_new_combo_after_lesson() -> None:
    v = AcquiredVocab()
    v.apply_lesson(teaching_material(), lesson_id="L5", at="2026-12-30T00:00:00+00:00")
    new_combo = TEST_COMBOS[0]
    rec = execute(v, message(new_combo), expect_meaning=reference_meaning(new_combo))
    assert rec["outcome"] == OUTCOME_CORRECT and rec["correct"] is True
    assert rec["answer"] == reference_meaning(new_combo)


def test_executor_unknown_signs_without_lesson() -> None:
    v = AcquiredVocab()
    new_combo = TEST_COMBOS[0]
    rec = execute(v, message(new_combo), expect_meaning=reference_meaning(new_combo))
    assert rec["outcome"] == OUTCOME_UNKNOWN_SIGNS
    assert len(rec["unknown_signs"]) == 3
    assert rec["answer"] is None


def test_executor_refrains_when_signs_known_but_no_rule() -> None:
    v = AcquiredVocab()
    v.apply_lesson(teaching_material(), lesson_id="L6", at="2026-12-30T00:00:00+00:00")
    v.rule = None
    v.rule_source = None
    new_combo = TEST_COMBOS[0]
    rec = execute(v, message(new_combo), expect_meaning=reference_meaning(new_combo))
    assert rec["outcome"] == OUTCOME_REFRAINED
    assert rec["correct"] is False


def test_executor_wrong_answer_is_counted_as_wrong() -> None:
    v = AcquiredVocab()
    v.apply_lesson({"signs": {"тар": "неверно", "на": "на поверхности", "бун": "полка"},
                    "rule": "правило"}, lesson_id="L7", at="2026-12-30T00:00:00+00:00")
    combo = ("тар", "на", "бун")
    rec = execute(v, message(combo), expect_meaning=reference_meaning(combo))
    assert rec["outcome"] == OUTCOME_WRONG and rec["correct"] is False


def test_evaluate_reports_absolute_counts() -> None:
    v = AcquiredVocab()
    v.apply_lesson(teaching_material(), lesson_id="L8", at="2026-12-30T00:00:00+00:00")
    ev = evaluate(v, TEST_COMBOS)
    assert ev["attempts"] == 12 and ev["correct"] == 12
    assert ev["wrong"] == 0 and ev["unknown_signs"] == 0 and ev["refrained"] == 0


# --- учитель -----------------------------------------------------------------
def test_teacher_receives_only_teaching_material() -> None:
    t = DeterministicTeacher(teaching_material())
    lesson = t.teach(test_messages=tuple(message(c) for c in TEST_COMBOS))
    assert lesson["llm"] is False
    assert "тар" in lesson["lesson_text"]
    for combo in TEST_COMBOS:
        assert message(combo) not in lesson["lesson_text"]


def test_teacher_leak_is_refused_loudly() -> None:
    """Защита срабатывает, если в материал учителя попало проверочное сообщение."""
    leaked_combo = TEST_COMBOS[0]
    leaked = message(leaked_combo)
    bad_material = dict(teaching_material())
    bad_material["examples"] = list(bad_material["examples"]) + [
        {"message": leaked, "meaning": reference_meaning(leaked_combo)}
    ]
    t = DeterministicTeacher(bad_material)
    try:
        t.teach(test_messages=(leaked,))
        raise AssertionError("ожидался TeacherLeakError")
    except TeacherLeakError:
        pass


def test_teacher_accepts_clean_material_without_error() -> None:
    """На чистом материале защита не срабатывает ложно."""
    t = DeterministicTeacher(teaching_material())
    lesson = t.teach(test_messages=tuple(message(c) for c in TEST_COMBOS))
    assert lesson["lesson_text"]
    assert t.stats()["calls"] == 1


def test_teacher_feedback_reports_result_without_personality() -> None:
    t = DeterministicTeacher(teaching_material())
    t.teach(test_messages=())
    attempt = {"message": "тар на бун", "answer": "кувшин — на поверхности — полка",
               "expect": "кувшин — на поверхности — полка"}
    fb = t.feedback(attempt, correct=True, test_messages=())
    assert "верен" in fb["feedback_text"]
    assert fb["llm"] is False


def test_lesson_text_contains_all_signs_and_rule() -> None:
    text = build_lesson_text(teaching_material())
    for sign, value in ALL_SIGNS.items():
        assert sign in text and value in text


# --- каналы усвоения ---------------------------------------------------------
def test_parse_teacher_text_extracts_pairs_and_rule() -> None:
    text = build_lesson_text(teaching_material())
    parsed = parse_teacher_text(text)
    assert parsed["parsed_signs"] == 8
    assert parsed["signs"]["тар"] == "кувшин"
    assert parsed["rule_found"] is True


def test_acquire_from_teacher_text_uses_text_source() -> None:
    v = AcquiredVocab()
    text = build_lesson_text(teaching_material())
    rep = acquire_from_teacher_text(v, text, lesson_id="L9", at="2026-12-30T00:00:00+00:00")
    assert rep["signs_saved"] == 8 and rep["rule_saved"] is True
    assert v.entries["тар"]["source"] == SOURCE_TEACHER_TEXT


def test_acquire_from_teacher_text_does_not_invent_unparsed() -> None:
    v = AcquiredVocab()
    rep = acquire_from_teacher_text(v, "Просто текст без соответствий.", lesson_id="L10",
                                    at="2026-12-30T00:00:00+00:00")
    assert rep["signs_saved"] == 0 and rep["rule_saved"] is False
    assert len(v.entries) == 0


def test_self_acquirer_infers_signs_from_observations() -> None:
    acq = SelfAcquirer()
    for c in TEACHING_COMBOS:
        acq.observe(message(c), reference_meaning(c))
    inferred = acq.infer()
    assert len(inferred["signs"]) == 8
    assert inferred["disputed"] == {}
    assert inferred["observations_used"] == 6


def test_self_acquirer_marks_contradiction_as_disputed() -> None:
    acq = SelfAcquirer()
    acq.observe("тар на бун", "кувшин — на поверхности — полка")
    acq.observe("тар на дас", "лента — на поверхности — стол")   # противоречие по знаку «тар»
    inferred = acq.infer()
    assert "тар" in inferred["disputed"]
    assert "тар" not in inferred["signs"]


def test_self_acquire_saves_signs_but_never_rule() -> None:
    acq = SelfAcquirer()
    for c in TEACHING_COMBOS:
        acq.observe(message(c), reference_meaning(c))
    v = AcquiredVocab()
    rep = acq.acquire(v, lesson_id="L11", at="2026-12-30T00:00:00+00:00")
    assert rep["signs_saved"] == 8
    assert rep["rule_saved"] is False
    assert v.has_rule() is False
    assert v.entries["тар"]["source"] == SOURCE_SELF_OBSERVED


def test_self_acquire_without_rule_yields_refrain_not_correct() -> None:
    acq = SelfAcquirer()
    for c in TEACHING_COMBOS:
        acq.observe(message(c), reference_meaning(c))
    v = AcquiredVocab()
    acq.acquire(v, lesson_id="L12", at="2026-12-30T00:00:00+00:00")
    ev = evaluate(v, TEST_COMBOS)
    assert ev["correct"] == 0 and ev["refrained"] == 12


# --- ситуация выбора обучения ------------------------------------------------
BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.1,
            loneliness=0.2, creativity=0.5, irritation=0.1)

# ОБЪЯВЛЕННОЕ ИНЖЕНЕРНОЕ УСЛОВИЕ (PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md §5).
# Предмет этих тестов — связь «потребность → желание → выбор», а не происхождение знаний,
# поэтому носителя усвоенного здесь нет по замыслу. Тесты проверяются при фоновом условии
# «усвоенное непусто»: acquired_count = 1. Это условие разработчика, как COST и
# NEED_LINKED_ACTIONS, и оно НЕ означает, что ядро здесь что-то усвоило.
ACQUIRED = 1


def test_need_opens_only_on_observed_failed_own_attempt() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t")
    assert sit.recognized_deficit is False
    rec = sit.observe_failed_attempt(message="тар на бун", unknown_signs=[], at="t0",
                                     acquired_count=ACQUIRED)
    assert rec["need_opened"] is False
    assert sit.need is None
    rec2 = sit.observe_failed_attempt(message="зет на бун", unknown_signs=["зет"], at="t1",
                                      acquired_count=ACQUIRED)
    assert rec2["need_opened"] is True
    assert sit.recognized_deficit is True
    assert sit.need["resolved"] is False


def test_no_need_means_no_wish_regardless_of_state() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t2")
    sit.observe_failed_attempt(message="тар на бун", unknown_signs=[], at="t0",
                               acquired_count=ACQUIRED)
    d = sit.desire_stage()["wish"]
    assert d["status"] == "release"
    assert d["reason"] == "no_open_need"


def test_need_present_produces_wish_from_need() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t3")
    sit.observe_failed_attempt(message="зет на бун", unknown_signs=["зет"], at="t0",
                               acquired_count=ACQUIRED)
    d = sit.desire_stage()["wish"]
    assert d["status"] == "wish"


def test_competence_confirmation_closes_need_of_this_section() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t4")
    sit.observe_failed_attempt(message="зет на бун", unknown_signs=["зет"], at="t0",
                               acquired_count=ACQUIRED)
    rec = sit.confirm_competence(at="t1", uid="u1")
    assert rec["need_closed"] is True
    assert sit.need["resolved"] is True
    d = sit.desire_stage()["wish"]
    assert d["status"] == "release"      # закрытая потребность гасит желание


def test_thought_stage_marks_unavailable_options_not_refusals() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t5")
    sit.observe_failed_attempt(message="зет на бун", unknown_signs=["зет"], at="t0",
                               acquired_count=ACQUIRED)
    thought = sit.thought_stage(new_material_available=False, has_acquired_skill=False,
                                helper_available=True, acquired_count=ACQUIRED)
    elig = thought["eligibility"]
    assert elig["learn_new"] is False and elig["apply_skill"] is False
    assert elig["pause"] is True
    kinds = {o["kind"] for o in thought["options"]}
    assert kinds == set(ACTION_LABEL)


def test_desire_addition_is_named_and_only_on_need_linked_actions() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t6")
    sit.observe_failed_attempt(message="зет на бун", unknown_signs=["зет"], at="t0",
                               acquired_count=ACQUIRED)
    thought = sit.thought_stage(new_material_available=True, has_acquired_skill=True,
                                helper_available=True, acquired_count=ACQUIRED)
    for o in thought["options"]:
        c = o["contributions"]
        assert set(c) >= {"base_benefit", "desire_addition", "cost"}
        assert c["cost"] == COST[o["kind"]]
        if o["kind"] in ("apply_skill", "learn_new"):
            assert c["desire_addition"] > 0
        else:
            assert c["desire_addition"] == 0.0


# --- новое условие: потребность открывается только из усвоенного ---------------
# Заявки П1, П2, П7 предрегистрации PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md.

def test_empty_acquired_blocks_need_and_deficit() -> None:
    """П1: при пустом усвоенном потребность НЕ открывается и дефицит НЕ признаётся."""
    sit = LearningSituation(BASE, need_id_prefix="e0")
    rec = sit.observe_failed_attempt(message="зет на кер", unknown_signs=["зет", "кер"],
                                     at="t0", acquired_count=0)
    assert rec["need_opened"] is False
    assert rec["need_blocked_reason"] == "усвоенное пусто"
    assert rec["acquired_count"] == 0
    assert sit.need is None
    assert sit.recognized_deficit is False
    assert sit.observed_basis == []


def test_empty_acquired_gives_release_not_wish() -> None:
    """П1: при пустом усвоенном желание — release, а не wish, и это не зависит от состояния."""
    sit = LearningSituation(BASE, need_id_prefix="e1")
    sit.observe_failed_attempt(message="зет на кер", unknown_signs=["зет", "кер"],
                               at="t0", acquired_count=0)
    d = sit.desire_stage()["wish"]
    assert d["status"] == "release"
    assert d["reason"] == "no_open_need"
    assert d["score"] == 0.0


def test_nonempty_acquired_opens_need_as_before() -> None:
    """П2: при непустом усвоенном и незнакомых знаках потребность открывается, как прежде."""
    sit = LearningSituation(BASE, need_id_prefix="e2")
    rec = sit.observe_failed_attempt(message="зет на кер", unknown_signs=["зет", "кер"],
                                     at="t0", acquired_count=3)
    assert rec["need_opened"] is True
    assert rec["need_blocked_reason"] is None
    assert sit.need is not None
    assert sit.need["acquired_count_at_open"] == 3
    assert sit.recognized_deficit is True
    d = sit.desire_stage()["wish"]
    assert d["status"] == "wish"


def test_acquired_count_is_required_not_defaulted() -> None:
    """Новое условие не может пройти молча: вызов без acquired_count обязан упасть."""
    sit = LearningSituation(BASE, need_id_prefix="e3")
    try:
        sit.observe_failed_attempt(message="зет на кер", unknown_signs=["зет"], at="t0")
    except TypeError:
        return
    raise AssertionError("вызов без acquired_count прошёл молча — это дефект")


def test_full_knowledge_still_blocks_need() -> None:
    """Прежнее поведение сохранено: нет незнакомых знаков — нет потребности, даже с усвоенным."""
    sit = LearningSituation(BASE, need_id_prefix="e4")
    rec = sit.observe_failed_attempt(message="тар на вэр", unknown_signs=[], at="t0",
                                     acquired_count=8)
    assert rec["need_opened"] is False
    assert rec["need_blocked_reason"] == "незнакомых знаков нет"
    assert sit.recognized_deficit is False


# --- научить Кристину учиться: тяга к новому растёт из усвоенного -------------
# Заявки У1–У4 и У7 предрегистрации PREREG-LEARN-TO-LEARN.md.

def _learn_new_base(acquired_count: int) -> float:
    """База пользы learn_new при прочих равных."""
    sit = LearningSituation(BASE, need_id_prefix="l")
    thought = sit.thought_stage(new_material_available=True, has_acquired_skill=True,
                                helper_available=True, acquired_count=acquired_count)
    opt = next(o for o in thought["options"] if o["kind"] == "learn_new")
    return float(opt["contributions"]["base_benefit"])


def test_learn_new_pull_is_weaker_when_nothing_acquired() -> None:
    """У1: при пустом усвоенном тяга узнать новое строго слабее, чем при непустом."""
    assert _learn_new_base(0) < _learn_new_base(3)


def test_learn_new_pull_grows_with_acquired() -> None:
    """У2: тяга узнать новое растёт с ростом усвоенного — ряд 0, 1, 3, 8 монотонно возрастает."""
    bases = [_learn_new_base(n) for n in (0, 1, 3, 8)]
    assert all(bases[i] < bases[i + 1] for i in range(len(bases) - 1)), bases


def test_empty_acquired_prefers_asking_source_over_self_study() -> None:
    """У3: при пустом усвоенном выбирается обращение к источнику, а не самостоятельное изучение."""
    sit = LearningSituation(BASE, need_id_prefix="l0")
    sit.observe_failed_attempt(message="зет на кер", unknown_signs=["зет", "кер"], at="t0",
                               acquired_count=0)
    thought = sit.thought_stage(new_material_available=True, has_acquired_skill=True,
                                helper_available=True, acquired_count=0)
    nets = {o["kind"]: o["net"] for o in thought["options"] if o["eligible"]}
    assert nets["ask_helper"] > nets["learn_new"], nets


def test_nonempty_acquired_keeps_learn_new_chosen() -> None:
    """У4: при непустом усвоенном и открытой потребности learn_new сохраняет первенство."""
    sit = LearningSituation(BASE, need_id_prefix="l1")
    sit.observe_failed_attempt(message="зет на кер", unknown_signs=["зет", "кер"], at="t0",
                               acquired_count=8)
    thought = sit.thought_stage(new_material_available=True, has_acquired_skill=True,
                                helper_available=True, acquired_count=8)
    nets = {o["kind"]: o["net"] for o in thought["options"] if o["eligible"]}
    assert nets["learn_new"] == max(nets.values()), nets


def test_thought_stage_requires_acquired_count() -> None:
    """У7: вызов thought_stage без acquired_count обязан упасть, а не пройти молча."""
    sit = LearningSituation(BASE, need_id_prefix="l2")
    try:
        sit.thought_stage(new_material_available=True, has_acquired_skill=True,
                          helper_available=True)
    except TypeError:
        return
    raise AssertionError("вызов thought_stage без acquired_count прошёл молча — это дефект")


def test_teacher_feedback_does_not_change_mood() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t7")
    sit.emotion_stage("frustration", 0.6)
    before = sit.state_view()
    rec = sit.apply_teacher_feedback("Разбор неверен.")
    assert rec["mood_unchanged"] is True
    assert sit.state_view() == before


def test_emotion_stage_uses_core_reaction_deltas() -> None:
    sit = LearningSituation(BASE, need_id_prefix="t8")
    rec = sit.emotion_stage("frustration", 0.6)
    assert rec["after"]["irritation"] > rec["before"]["irritation"]
    assert rec["after"]["happiness"] < rec["before"]["happiness"]
