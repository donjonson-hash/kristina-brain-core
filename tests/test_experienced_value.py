"""Тесты ценности дела из опыта ядра и связи «потребность → закрывающие действия»."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.experienced_value import (  # noqa: E402
    ExperiencedMatter,
    average_value,
    learned_closing_actions,
    measure_effect,
)

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.3,
            loneliness=0.2, creativity=0.5, irritation=0.4)


def test_measure_effect_uses_core_balance_formula() -> None:
    """Формула ядра: ценность = облегчение минус затрата, обе из измерения до и после."""
    after = dict(BASE, happiness=0.8, irritation=0.2, anxiety=0.15, energy=0.68)
    e = measure_effect(BASE, after)
    assert e["relief"] > 0
    assert e["value"] == round(e["relief"] - e["cost"], 8)
    assert "valuation.py::_balance" in e["formula"]


def test_no_state_change_gives_zero_effect() -> None:
    e = measure_effect(BASE, dict(BASE))
    assert e["value"] == 0.0


def test_average_value_is_mean_of_attempts() -> None:
    assert average_value([{"value": 0.3}, {"value": 0.0}, {"value": 0.0}]) == 0.1
    assert average_value([]) == 0.0


def test_value_from_experience_ignores_assigned_gain() -> None:
    """Назначенная ценность хранится отдельно и в ценность из опыта не входит."""
    m1 = ExperiencedMatter(subject="a", fast_state=BASE, assigned_gain=0.9)
    m2 = ExperiencedMatter(subject="b", fast_state=BASE, assigned_gain=0.1)
    delta = dict(energy=-0.02, happiness=+0.20, irritation=-0.15, anxiety=-0.10)
    for m in (m1, m2):
        st = dict(BASE)
        for _ in range(3):
            st = {k: max(0.0, min(1.0, st[k] + delta.get(k, 0.0))) for k in st}
            m.observe_outcome(at_minutes=0.0, action="learn_new", outcome="refused",
                              state_after=st, closed_need=False)
    assert m1.value() == m2.value()
    assert m1.nominal_value() != m2.nominal_value()


def test_different_effect_gives_different_value() -> None:
    strong = ExperiencedMatter(subject="s", fast_state=BASE)
    weak = ExperiencedMatter(subject="w", fast_state=BASE)
    ds = dict(energy=-0.02, happiness=+0.30, irritation=-0.20, anxiety=-0.15)
    dw = dict(energy=-0.02, happiness=+0.01, irritation=-0.01, anxiety=-0.01)
    for m, d in ((strong, ds), (weak, dw)):
        st = dict(BASE)
        for _ in range(3):
            st = {k: max(0.0, min(1.0, st[k] + d.get(k, 0.0))) for k in st}
            m.observe_outcome(at_minutes=0.0, action="learn_new", outcome="refused",
                              state_after=st, closed_need=False)
    assert strong.value() != weak.value()
    assert strong.value() > weak.value()


def test_need_opens_only_after_refused_attempt() -> None:
    m = ExperiencedMatter(subject="n", fast_state=BASE)
    assert m.need is None
    m.observe_outcome(at_minutes=0.0, action="learn_new", outcome="success",
                      state_after=dict(BASE), closed_need=True)
    assert m.need is None
    m2 = ExperiencedMatter(subject="n2", fast_state=BASE)
    m2.observe_outcome(at_minutes=0.0, action="learn_new", outcome="refused",
                       state_after=dict(BASE), closed_need=False)
    assert m2.need is not None and m2.need["resolved"] is False


def test_learned_closing_actions_comes_from_history_only() -> None:
    assert learned_closing_actions([]) == []
    hist = [{"action": "learn_new", "closed_need": True},
            {"action": "apply_skill", "closed_need": False}]
    assert learned_closing_actions(hist) == ["learn_new"]
    hist2 = [{"action": "apply_skill", "closed_need": True},
             {"action": "learn_new", "closed_need": False}]
    assert learned_closing_actions(hist2) == ["apply_skill"]


def test_closing_action_resolves_need() -> None:
    m = ExperiencedMatter(subject="c", fast_state=BASE)
    m.observe_outcome(at_minutes=0.0, action="learn_new", outcome="refused",
                      state_after=dict(BASE), closed_need=False)
    assert m.need is not None
    assert m.need["resolved"] is False
    m.observe_outcome(at_minutes=30.0, action="learn_new", outcome="success",
                      state_after=dict(BASE), closed_need=True)
    assert m.need is not None
    assert m.need["resolved"] is True
    assert m.learned_closing() == ["learn_new"]
