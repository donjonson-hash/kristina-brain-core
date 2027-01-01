"""Тесты модуля власти желания (desire_power).

Проверяют формулы оценки, гейт статуса желания в опыте 1 и поведение гейта
действия ядра в опыте 2. Все тесты локальные, без сети и без LLM.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.desire_power import (  # noqa: E402
    best_in_linked,
    evaluate_options,
    leader_of,
    run_choice_cell,
    run_gate_experiment,
)
from kristina_brain.learning_situation import COST, NEED_LINKED_ACTIONS  # noqa: E402

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.1,
            loneliness=0.2, creativity=0.5, irritation=0.1)
LOWC = dict(BASE, curiosity=0.15)


def test_do_other_base_includes_declared_attractiveness() -> None:
    """Привлекательность альтернативы входит в базу do_other и никуда больше."""
    opts = evaluate_options(BASE, wish_score=0.0, alternative_attractiveness=0.4)
    by = {o["kind"]: o for o in opts}
    assert by["do_other"]["contributions"]["alternative_attractiveness"] == 0.4
    for kind, o in by.items():
        if kind != "do_other":
            assert o["contributions"]["alternative_attractiveness"] == 0.0


def test_desire_addition_only_on_need_linked_actions() -> None:
    opts = evaluate_options(BASE, wish_score=0.5, alternative_attractiveness=0.0)
    for o in opts:
        if o["kind"] in NEED_LINKED_ACTIONS:
            assert o["contributions"]["desire_addition"] == 0.5
        else:
            assert o["contributions"]["desire_addition"] == 0.0


def test_cost_is_declared_and_subtracted() -> None:
    opts = evaluate_options(BASE, wish_score=0.0, alternative_attractiveness=0.0)
    for o in opts:
        assert o["contributions"]["cost"] == COST[o["kind"]]
        if o["eligible"]:
            assert o["net"] == round(o["contributions"]["base_benefit"]
                                     + o["contributions"]["desire_addition"] - COST[o["kind"]], 8)


def test_leader_can_be_outside_need_linked_set() -> None:
    """При достаточной привлекательности альтернативы лидер вне N — этого требует опыт 1."""
    opts = evaluate_options(LOWC, wish_score=0.0, alternative_attractiveness=0.8)
    lead, _ = leader_of(opts)
    assert lead == "do_other"
    assert lead not in NEED_LINKED_ACTIONS


def test_without_attractiveness_leader_stays_inside_linked_set() -> None:
    """Привлекательность 0 — лидер в N, как и доказано теоремой."""
    opts = evaluate_options(BASE, wish_score=0.0, alternative_attractiveness=0.0)
    lead, _ = leader_of(opts)
    assert lead in NEED_LINKED_ACTIONS


def test_choice_cell_applies_wish_status_gate() -> None:
    """Гейт статуса желания применён: при hold счёт желания равен нулю."""
    low = dict(BASE, curiosity=0.35)          # интерес есть, но желание не достигает wish
    cell = run_choice_cell(low, with_need=True, alternative_attractiveness=0.4, seed="t")
    assert cell["wish_status"] != "wish"
    assert cell["wish_score"] == 0.0
    assert all(o["contributions"]["desire_addition"] == 0.0 for o in cell["options"])


def test_choice_cell_without_need_has_no_wish() -> None:
    cell = run_choice_cell(BASE, with_need=False, alternative_attractiveness=0.4, seed="t")
    assert cell["wish_status"] == "release"
    assert cell["wish_score"] == 0.0


def test_choice_cell_flip_when_wish_exceeds_gap() -> None:
    """Перелом происходит там, где лидер вне N и желание сильнее разрыва."""
    cell = run_choice_cell(BASE, with_need=True, alternative_attractiveness=0.2, seed="t")
    assert cell["leader_in_N"] is True          # лидер уже в N — менять нечего
    high = dict(BASE, curiosity=0.8)
    cell2 = run_choice_cell(high, with_need=True, alternative_attractiveness=0.2, seed="t")
    assert cell2["wish_status"] == "wish"
    assert cell2["wish_score"] > 0.0


def test_gate_commits_with_need_and_not_without() -> None:
    """Опыт 2: желание от потребности инициирует действие, без потребности — нет."""
    a = run_gate_experiment(with_need=True, brake=False)
    b = run_gate_experiment(with_need=False, brake=False)
    assert a["committed_ticks"] > 0 and a["proposals"] > 0
    assert b["committed_ticks"] == 0 and b["proposals"] == 0
    assert a["wish_status"] == "wish" and b["wish_status"] == "release"
    assert a["desire_input"] > 0.0 and b["desire_input"] == 0.0


def test_gate_brake_blocks_even_with_strong_desire() -> None:
    """Тормоз запрещает запуск независимо от силы желания."""
    a = run_gate_experiment(with_need=True, brake=True)
    assert a["desire_input"] > 0.0
    assert a["committed_ticks"] == 0 and a["proposals"] == 0
    assert a["last_reason"] == "blocked_by_brake"


def test_best_in_linked_is_from_declared_set() -> None:
    opts = evaluate_options(BASE, wish_score=0.0, alternative_attractiveness=0.0)
    kind, val = best_in_linked(opts)
    assert kind in NEED_LINKED_ACTIONS
    assert val == max(o["net"] for o in opts if o["eligible"] and o["kind"] in NEED_LINKED_ACTIONS)
