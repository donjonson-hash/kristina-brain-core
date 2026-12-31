"""Тесты: отображение ключей состояния выводится из опыта ядра."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learned_relief_mapping import (  # noqa: E402
    MIN_DIFFERENCE,
    MIN_OBSERVATIONS,
    ReliefLearner,
)


def feed(learner: ReliefLearner, deltas: dict[str, float], need_closed: bool, n: int = 1) -> None:
    for _ in range(n):
        learner.observe(deltas=deltas, need_closed=need_closed)


def test_learns_growth_is_relief_when_closure_follows_growth() -> None:
    lr = ReliefLearner()
    for _ in range(6):
        lr.observe(deltas={"curiosity": 0.16, "loneliness": -0.08}, need_closed=True)
        lr.observe(deltas={"curiosity": -0.16, "loneliness": 0.08}, need_closed=False)
    m = lr.derive()
    assert "curiosity" in m["good_up"]
    assert "loneliness" in m["good_down"]
    assert m["derived"] is True


def test_learns_different_mapping_from_different_environment() -> None:
    a = ReliefLearner()
    b = ReliefLearner()
    for _ in range(6):
        a.observe(deltas={"curiosity": 0.16}, need_closed=True)
        a.observe(deltas={"curiosity": -0.16}, need_closed=False)
        b.observe(deltas={"happiness": 0.15}, need_closed=True)
        b.observe(deltas={"happiness": -0.15}, need_closed=False)
    assert a.derive()["good_up"] == ["curiosity"]
    assert b.derive()["good_up"] == ["happiness"]


def test_no_link_yields_no_mapping() -> None:
    lr = ReliefLearner()
    for i in range(12):
        lr.observe(deltas={"curiosity": 0.05 if i % 2 == 0 else -0.05},
                   need_closed=(i % 3 == 0))
    m = lr.derive()
    assert m["good_up"] == [] and m["good_down"] == []
    assert m["derived"] is False


def test_insufficient_observations_yields_no_conclusion() -> None:
    lr = ReliefLearner()
    lr.observe(deltas={"curiosity": 0.1}, need_closed=True)
    lr.observe(deltas={"curiosity": -0.1}, need_closed=False)
    m = lr.derive()
    assert m["good_up"] == []
    assert m["per_key"]["curiosity"]["verdict"] == "недостаточно наблюдений"


def test_value_uses_only_derived_keys() -> None:
    lr = ReliefLearner()
    for _ in range(6):
        lr.observe(deltas={"curiosity": 0.16}, need_closed=True)
        lr.observe(deltas={"curiosity": -0.16}, need_closed=False)
    before = {k: 0.5 for k in FAST_STATE_KEYS}
    after = dict(before, curiosity=0.7)
    v = lr.value_with_learned_mapping(before, after)
    assert v["derived"] is True
    assert v["value"] > 0
    assert "curiosity_up" in v["relief_parts"]
    # happiness в отображение не выведен, поэтому его рост ценности не даёт
    v2 = lr.value_with_learned_mapping(before, dict(before, happiness=0.9))
    assert v2["value"] == 0.0


def test_declared_constants_are_named() -> None:
    assert MIN_OBSERVATIONS == 4 and MIN_DIFFERENCE == 0.25
