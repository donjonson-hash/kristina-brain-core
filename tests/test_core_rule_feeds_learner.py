"""Тесты: правило компетенции ядра питает ученика (а не строка драйвера)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.learned_relief_mapping import ReliefLearner  # noqa: E402
from kristina_brain.self_competence import (  # noqa: E402
    COMPETENCE_THRESHOLD,
    MIN_ATTEMPTS,
    SelfCompetence,
)


def feed_with_core_rule(success_pattern: list[bool], deltas_for_success: dict[str, float],
                        threshold: float = COMPETENCE_THRESHOLD) -> tuple[dict[str, Any], SelfCompetence]:
    """Ученика питает правило компетенции ядра, а не внешний флаг."""
    learner = ReliefLearner()
    comp = SelfCompetence(min_attempts=MIN_ATTEMPTS, threshold=threshold)
    for i, ok in enumerate(success_pattern):
        comp.record_outcome(action="a", success=ok, at_minutes=float(i))
        decision = comp.decide()
        closed = bool(decision["decision_confirm"])          # правило ядра
        deltas = deltas_for_success if ok else {k: -v for k, v in deltas_for_success.items()}
        learner.observe(deltas=deltas, need_closed=closed)
    return learner.derive(), comp


def test_closure_comes_from_core_rule_not_driver_line() -> None:
    m, comp = feed_with_core_rule([True, True, True, True],
                                  {"curiosity": 0.16, "loneliness": -0.08, "creativity": 0.07})
    assert comp.confirmed is True
    assert comp.last_decision is not None
    assert comp.last_decision["decided_by"] == "core_own_outcome_history"


def test_few_successes_high_threshold_no_closure_no_mapping() -> None:
    m, comp = feed_with_core_rule([True, False, False, True, False, False],
                                  {"curiosity": 0.16}, threshold=0.6)
    assert comp.confirmed is False
    assert m["derived"] is False


def test_same_pattern_low_threshold_gives_closure_and_mapping() -> None:
    """Смена порога меняет и закрытие, и вывод ученика — питает именно правило ядра."""
    m, comp = feed_with_core_rule([True, False, False, True, False, False],
                                  {"curiosity": 0.16}, threshold=0.3)
    assert comp.confirmed is True
    assert m["derived"] is True


def test_confirmation_is_sticky_and_can_invert_observed_correlation() -> None:
    """Найденное свойство: подтверждение липкое, и это может перевернуть наблюдаемую связь."""
    m, comp = feed_with_core_rule([True, True, True, True, False, False],
                                  {"curiosity": 0.16, "loneliness": -0.08, "creativity": 0.07})
    # подтверждение наступило на 3-м эпизоде и держится, поэтому закрытия есть и на
    # нисходящих сдвигах -> направление вывода оказывается обратным задуманному
    assert comp.confirmed is True
    assert "curiosity" in m["good_down"]        # выведено «снижение — облегчение»
