"""Тесты: отображение ключей состояния на облегчение, охватывающее все семь."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.emotions import FAST_STATE_KEYS, REACTION_DELTAS              # noqa: E402
from kristina_brain.environment_reaction import EnvironmentEvent, react_to_event   # noqa: E402
from kristina_brain.experienced_value import measure_effect                       # noqa: E402
from kristina_brain.full_relief_mapping import (                                  # noqa: E402
    GOOD_DOWN, GOOD_UP, RESOURCE, measure_effect_full,
)

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.3,
            loneliness=0.2, creativity=0.5, irritation=0.4)

EV_CURIOSITY = EnvironmentEvent(name="нов", novelty=0.8, relevance=0.7, valence_hint=0.5, intensity=0.7, norm_fit=0.2)
EV_WARMTH = EnvironmentEvent(name="знак", novelty=0.1, relevance=0.2, valence_hint=0.5, intensity=0.5, norm_fit=0.1)
EV_FRUSTRATION = EnvironmentEvent(name="плохо", novelty=0.3, relevance=0.6, valence_hint=-0.6, intensity=0.8, norm_fit=-0.3)


def test_full_mapping_covers_all_seven_keys():
    assert set(GOOD_UP) | set(GOOD_DOWN) | set(RESOURCE) == set(FAST_STATE_KEYS)
    assert len(FAST_STATE_KEYS) == 7


def test_old_mapping_unchanged_and_ignores_curiosity():
    """Старое отображение не тронуто и по-прежнему игнорирует curiosity."""
    after = dict(BASE, curiosity=0.95)
    old = measure_effect(BASE, after)
    assert old["relief"] == 0.0                     # curiosity не участвует
    new = measure_effect_full(BASE, after)
    assert new["relief"] > 0                         # а в новом участвует


def test_curiosity_reaction_becomes_valuable_under_full_mapping():
    st = dict(BASE)
    old_v, new_v = [], []
    for _ in range(3):
        r = react_to_event(st, EV_CURIOSITY)
        after = dict(r["state_after"])
        old_v.append(measure_effect(st, after)["value"])
        new_v.append(measure_effect_full(st, after)["value"])
        st = after
    assert sum(old_v) / 3 < sum(new_v) / 3
    assert sum(new_v) / 3 > 0


def test_frustration_negative_under_both_mappings():
    st = dict(BASE)
    for _ in range(3):
        r = react_to_event(st, EV_FRUSTRATION)
        after = dict(r["state_after"])
        assert measure_effect(st, after)["value"] < 0
        assert measure_effect_full(st, after)["value"] < 0
        st = after


def test_full_mapping_records_relief_parts_per_key():
    after = dict(BASE, happiness=0.7, curiosity=0.9, loneliness=0.1)
    new = measure_effect_full(BASE, after)
    assert new["relief_parts"]["happiness_up"] > 0
    assert new["relief_parts"]["curiosity_up"] > 0
    assert new["relief_parts"]["loneliness_down"] > 0
