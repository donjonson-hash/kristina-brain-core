"""Тесты оставшихся проверок: текст среды, эффекты порядка, робастность."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.environment_from_text import (  # noqa: E402
    CoreExperience,
    event_from_text,
    react_to_text,
)
from kristina_brain.experienced_value import measure_effect  # noqa: E402
from kristina_brain.full_relief_mapping import measure_effect_full  # noqa: E402

BASE_A = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.3,
              loneliness=0.2, creativity=0.5, irritation=0.4)
BASE_C = dict(energy=0.9, happiness=0.2, curiosity=0.9, anxiety=0.7,
              loneliness=0.6, creativity=0.7, irritation=0.6)
TEXT = "новый знак сообщение важно"


def test_same_text_different_novelty_with_different_experience() -> None:
    e1 = CoreExperience()
    e2 = CoreExperience()
    e2.learn_from(TEXT)
    p1 = event_from_text(TEXT, e1)
    p2 = event_from_text(TEXT, e2)
    assert p1["novelty"] == 1.0 and p2["novelty"] == 0.0


def test_closing_need_lowers_relevance() -> None:
    e_open = CoreExperience()
    e_closed = CoreExperience()
    e_closed.close_need()
    assert event_from_text(TEXT, e_open)["relevance"] > 0
    assert event_from_text(TEXT, e_closed)["relevance"] == 0.0


def test_same_text_gives_different_reaction_with_experience() -> None:
    e1 = CoreExperience()
    e2 = CoreExperience()
    e2.learn_from(TEXT)
    r1 = react_to_text(BASE_A, TEXT, e1)["reaction_from_core_rule"]
    r2 = react_to_text(BASE_A, TEXT, e2)["reaction_from_core_rule"]
    assert r1 != r2


def test_curiosity_invisible_in_old_mapping_for_all_bases() -> None:
    """Робастность главного факта: старое отображение игнорирует curiosity при любом BASE."""
    for base in (BASE_A, BASE_C):
        st = dict(base)
        after = dict(st)
        after["curiosity"] = min(1.0, after["curiosity"] + 0.16)
        assert measure_effect(st, after)["relief"] == 0.0
        assert measure_effect_full(st, after)["relief"] > 0
