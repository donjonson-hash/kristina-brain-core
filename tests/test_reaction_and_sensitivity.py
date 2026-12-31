"""Тесты: эффект из реакции ядра и чувствительность к константам.

Перенесено 31.12.2026 из сборки Brain-Core-Learning-With-Teacher-0.1 вместе с механизмами;
текст вычищен линтером одновременно с исходной сборкой 31.12.2026.

НЕ ПЕРЕНЕСЕНО осознанно: тест `test_sensitivity_journals_match_declared_claims`.
Он проверяет ЖУРНАЛЫ ПРОГОНОВ (`sensitivity-runs/*/journal.json`) — свидетельства
исследовательского опыта, а не механизм. В живой линии этих журналов нет и быть не
должно, поэтому здесь он был бы либо вечно падающим, либо требовал бы переноса данных
эксперимента в боевой репозиторий. Сам тест сохранён в исходной сборке по пути
Brain-Core-Learning-With-Teacher-0.1/tests/test_reaction_and_sensitivity.py и остаётся
там исполняемым. Здесь он не удалён молча: его отсутствие объявлено.

ВНИМАНИЕ: это один из ДВУХ файлов переноса, которые НЕ побайтово идентичны исходной
сборке — он отличается ровно одним объявленно не перенесённым тестом и этой шапкой."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.emotions import FAST_STATE_KEYS, REACTION_DELTAS  # noqa: E402
from kristina_brain.reaction_driven_effect import (  # noqa: E402
    apply_core_reaction,
    effect_from_core_reaction,
)

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.3,
            loneliness=0.2, creativity=0.5, irritation=0.4)


def test_effect_uses_core_reaction_table_not_handwritten_deltas() -> None:
    """Величина сдвига берётся из REACTION_DELTAS ядра."""
    e = effect_from_core_reaction(BASE, "warmth", 0.8)
    assert e["delta_source"] == "emotions.REACTION_DELTAS"
    assert e["deltas_applied"]["happiness"] == REACTION_DELTAS["warmth"]["happiness"]
    assert e["deltas_applied"]["loneliness"] == REACTION_DELTAS["warmth"]["loneliness"]


def test_same_reaction_gives_same_effect_for_different_matters() -> None:
    e1 = effect_from_core_reaction(BASE, "warmth", 0.8)
    e2 = effect_from_core_reaction(dict(BASE), "warmth", 0.8)
    assert e1["value"] == e2["value"]


def test_different_reactions_give_different_effects() -> None:
    warm = effect_from_core_reaction(BASE, "warmth", 0.8)
    neutral = effect_from_core_reaction(BASE, "neutral", 0.1)
    assert warm["value"] != neutral["value"]
    assert warm["value"] > neutral["value"]


def test_reaction_changes_only_core_state_keys() -> None:
    after = apply_core_reaction(BASE, "warmth", 0.8)
    assert set(after) == set(FAST_STATE_KEYS)
    for _k, v in after.items():
        assert 0.0 <= v <= 1.0


def test_zero_intensity_gives_no_state_change() -> None:
    after = apply_core_reaction(BASE, "warmth", 0.0)
    for k in FAST_STATE_KEYS:
        assert after[k] == BASE[k]
