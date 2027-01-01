"""Тесты зонда границы возврата и аналитического порога ценности.

Перенесено 31.12.2026 из сборки Brain-Core-Learning-With-Teacher-0.1 вместе с
механизмами unfinished_business; текст вычищен линтером одновременно с исходной
сборкой 31.12.2026.

НЕ ПЕРЕНЕСЕНО осознанно: два теста, читающие ЖУРНАЛЫ ПРОГОНОВ
(`boundary-runs/*/journal.json`) — свидетельства исследовательского опыта, а не
механизм. Это `test_boundary_journal_matches_declared_claims` и
`test_z2_prediction_recorded_with_honest_mismatch`. В живой линии этих журналов нет
и быть не должно, поэтому здесь они были бы либо вечно падающими, либо требовали бы
переноса данных эксперимента в боевой репозиторий. Оба теста сохранены в исходной
сборке по пути Brain-Core-Learning-With-Teacher-0.1/tests/test_return_boundary.py и
остаются там исполняемыми. Здесь они не удалены молча: их отсутствие объявлено.

ВНИМАНИЕ: это один из ДВУХ файлов переноса, которые НЕ побайтово идентичны исходной
сборке — он отличается ровно двумя объявленно не перенесёнными тестами и этой шапкой.
Остальные файлы переноса идентичны побайтово, проверено sha256."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.unfinished_business import (  # noqa: E402
    COST,
    HALF_LIFE_MINUTES,
    discounted_gain,
)

BOUNDARY = 0.25 / (2 ** (-75.0 / HALF_LIFE_MINUTES) / 2.0)   # аналитический порог ценности


def test_analytic_boundary_value() -> None:
    """Порог ценности, при котором возврат возможен при нулевой задержке."""
    assert abs(BOUNDARY - 0.7071067811865476) < 1e-9


def test_below_boundary_value_never_exceeds_cost_at_first_moment() -> None:
    for gain in (0.40, 0.55, 0.70):
        assert discounted_gain(gain, 75.0, 1) <= COST


def test_above_boundary_value_exceeds_cost_at_first_moment() -> None:
    for gain in (0.85, 1.00):
        assert discounted_gain(gain, 75.0, 1) > COST


def test_exact_boundary_is_strict_not_inclusive() -> None:
    """Правило строгое: ровно на пороге превышения затрат нет."""
    assert discounted_gain(BOUNDARY, 75.0, 1) == COST
    assert not (discounted_gain(BOUNDARY, 75.0, 1) > COST)
