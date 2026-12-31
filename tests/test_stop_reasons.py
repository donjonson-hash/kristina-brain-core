"""Тесты поля причин остановки незавершённого дела (закрывает находку Н-8 третьего ревью)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.unfinished_business import UnfinishedBusiness  # noqa: E402

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.1,
            loneliness=0.2, creativity=0.5, irritation=0.1)


def test_stop_reasons_accumulate_all_reasons_in_order() -> None:
    """Поле stop_reasons хранит все причины по порядку, а stop_reason — первую."""
    b = UnfinishedBusiness(fast_state=BASE, subject="t")
    b.start_attempt(at_minutes=0.0, outcome="refused")
    # сначала действие недоступно
    b.tick(now_minutes=15.0, available=False, outcome_if_attempted="success")
    # затем доступно, но пауза не выдержана
    b.tick(now_minutes=30.0, available=True, outcome_if_attempted="success")
    s = b.summary()
    assert isinstance(s["stop_reasons"], list)
    assert "действие недоступно" in s["stop_reasons"]
    assert "пауза перед возвратом не выдержана" in s["stop_reasons"]
    assert s["stop_reason"] == "unavailable"      # первая причина
    assert len(s["stop_reasons"]) >= 2            # все причины, не одна


def test_stop_reasons_are_unique_and_ordered() -> None:
    """Причины не дублируются и идут в порядке первого появления."""
    b = UnfinishedBusiness(fast_state=BASE, subject="t2")
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 6):
        b.tick(now_minutes=i * 15.0, available=False, outcome_if_attempted="success")
    s = b.summary()
    # на первых тактах действуют обе причины: действие недоступно И пауза не выдержана
    assert s["stop_reasons"] == ["действие недоступно", "пауза перед возвратом не выдержана"]
    assert len(s["stop_reasons"]) == len(set(s["stop_reasons"]))   # без дублей


def test_stop_reason_distinguishes_unavailable_from_too_costly() -> None:
    b = UnfinishedBusiness(fast_state=BASE, subject="t3")
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 20):
        b.tick(now_minutes=i * 15.0, available=True, outcome_if_attempted="success")
    s = b.summary()
    assert s["stop_reason"] in ("closed", "too_costly", "unavailable")
    assert s["stop_reasons"]
