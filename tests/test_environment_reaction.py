"""Тесты: реакция возникает из поведения среды, а не задаётся сценарием."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.emotions import REACTION_DELTAS                          # noqa: E402
from kristina_brain.environment_reaction import (                            # noqa: E402
    EnvironmentEvent, apply_core_reaction, react_to_event,
)
from kristina_brain.experienced_value import COST_DOWN, RELIEF_DOWN, RELIEF_UP  # noqa: E402
from kristina_brain.perception import map_appraisal_to_reaction               # noqa: E402

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.3,
            loneliness=0.2, creativity=0.5, irritation=0.4)

EV_NOVEL = EnvironmentEvent(name="нов", novelty=0.8, relevance=0.7, valence_hint=0.5, intensity=0.7, norm_fit=0.2)
EV_FAM = EnvironmentEvent(name="знак", novelty=0.1, relevance=0.2, valence_hint=0.5, intensity=0.5, norm_fit=0.1)
EV_BAD = EnvironmentEvent(name="плохо", novelty=0.3, relevance=0.6, valence_hint=-0.6, intensity=0.8, norm_fit=-0.3)
EV_NULL = EnvironmentEvent(name="пусто", novelty=0.02, relevance=0.02, valence_hint=0.02, intensity=0.02)


def test_reaction_comes_from_core_rule_not_from_scenario():
    r = react_to_event(BASE, EV_NOVEL)
    assert r["reaction_from_core_rule"] == "curiosity"
    assert r["rule_version"] == "reaction-map.v1"
    assert r["rule_reason"] == "positive_novel"


def test_different_events_give_different_reactions():
    got = {react_to_event(BASE, e)["reaction_from_core_rule"]
           for e in (EV_NOVEL, EV_FAM, EV_BAD, EV_NULL)}
    assert got == {"curiosity", "warmth", "frustration", "neutral"}


def test_rule_prediction_matches_observed_reaction():
    for e in (EV_NOVEL, EV_FAM, EV_BAD, EV_NULL):
        predicted = map_appraisal_to_reaction(e.appraisal())["reaction"]
        actual = react_to_event(BASE, e)["reaction_from_core_rule"]
        assert predicted == actual


def test_same_event_gives_same_effect_for_different_matters():
    a = react_to_event(BASE, EV_FAM)["effect"]["value"]
    b = react_to_event(dict(BASE), EV_FAM)["effect"]["value"]
    assert a == b


def test_frustration_gives_negative_value():
    r = react_to_event(BASE, EV_BAD)
    assert r["reaction_from_core_rule"] == "frustration"
    assert r["effect"]["value"] < 0


def test_relief_formula_ignores_curiosity_deltas():
    """Ключевая находка: дельты curiosity не влияют на облегчение."""
    r = react_to_event(BASE, EV_NOVEL)
    assert r["reaction_from_core_rule"] == "curiosity"
    deltas = r["deltas_actually_applied"]
    affecting = {k: v for k, v in deltas.items() if v and k in (RELIEF_UP + RELIEF_DOWN)}
    ignored = {k: v for k, v in deltas.items() if v and k not in (RELIEF_UP + RELIEF_DOWN + COST_DOWN)}
    assert affecting == {}                      # ни одна дельта curiosity не влияет на облегчение
    assert "curiosity" in ignored and "creativity" in ignored


def test_warmth_deltas_all_affect_relief():
    r = react_to_event(BASE, EV_FAM)
    deltas = r["deltas_actually_applied"]
    affecting = {k: v for k, v in deltas.items() if v and k in (RELIEF_UP + RELIEF_DOWN)}
    assert set(affecting) == {"happiness", "anxiety", "irritation"}
    assert r["effect"]["value"] > 0
