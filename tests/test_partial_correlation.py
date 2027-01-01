"""Тесты: порог различия на частичной корреляции (закрывает упрёк о тавтологии)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learned_relief_mapping import ReliefLearner  # noqa: E402

KEY = "curiosity"


def build(rate_up: float, rate_down: float, n_per: int = 10) -> dict[str, Any]:
    lr = ReliefLearner()
    nu = round(rate_up * n_per)
    nd = round(rate_down * n_per)
    for i in range(n_per):
        d = {k: 0.0 for k in FAST_STATE_KEYS}
        d[KEY] = 0.16
        lr.observe(deltas=d, need_closed=(i < nu))
    for i in range(n_per):
        d = {k: 0.0 for k in FAST_STATE_KEYS}
        d[KEY] = -0.16
        lr.observe(deltas=d, need_closed=(i < nd))
    return lr.derive()


def test_derives_at_partial_correlation_above_threshold() -> None:
    m = build(0.75, 0.25)
    assert m["derived"] is True and KEY in m["good_up"]


def test_derives_at_weak_correlation_just_above_threshold() -> None:
    m = build(0.60, 0.30)
    assert m["derived"] is True and KEY in m["good_up"]


def test_refrains_below_threshold() -> None:
    """Порог напрягается: разница 0,2 ниже порога 0,25 — вывода нет."""
    m = build(0.55, 0.45)
    assert m["derived"] is False
    assert KEY not in m["good_up"] and KEY not in m["good_down"]


def test_reverse_correlation_gives_opposite_direction() -> None:
    m = build(0.25, 0.75)
    assert m["derived"] is True and KEY in m["good_down"]


def test_threshold_does_real_work_between_two_differences() -> None:
    above = build(0.60, 0.30)      # разница 0,3 -> вывод
    below = build(0.55, 0.45)      # разница 0,2 -> воздержание
    assert above["derived"] is True
    assert below["derived"] is False
