"""Synthetic stage 5. No current priority weights, model calls or outgoing messages."""
from __future__ import annotations

import runpy
from datetime import timedelta
from pathlib import Path

from kristina_brain import AI_COMPANION_PACK
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.personal_value import Reflection, reflect
from kristina_brain.preference_change import Position
from kristina_brain.self_appraisal import Action, Observation
from kristina_brain.value_learning import Effect, Learned, Review, Tradeoff, derive

CONTROL = runpy.run_path(str(Path(__file__).with_name("personal_value.py")))
TARGET: Action = CONTROL["STATEMENT"]
START, BASE = TARGET.event.at, CONTROL["BASE"]
EFFECTS = (Effect("truth", 1.0, 1.0, 0.8), Effect("safety", -0.6, -0.6, 0.2))


def history() -> tuple[Review, ...]:
    """Two past actions, four private reviews. The acts themselves remain unchanged."""
    def earlier(key: str, days: int, aim: str) -> Action:
        event = Episode("hearing", key, START - timedelta(days=days), ())
        return Action(event, "kristina", "investigator", True, aim)

    first = Tradeoff(earlier("incident-1", 6, "speak_up"), "leave", "truth", "safety", True)
    second = Tradeoff(earlier("incident-2", 3, "wait"), "correct_record", "safety", "truth", True)

    def review(case: Tradeoff, version: int, hour: int, preferred: str) -> Review:
        at = START + timedelta(hours=hour)
        basis = f"note-{case.act.event.event_id}-{version}"
        return Review(case, "kristina", version, basis, at, at, Position(frozenset({preferred})))

    return (review(first, 1, -96, "speak_up"), review(second, 1, -24, "correct_record"),
            review(first, 2, 2, "leave"), review(second, 2, 4, "wait"))


def experiment() -> list[tuple[Learned, Reflection]]:
    feeling = Assessment("concern", 1.0, "kristina", cause="statement", focus="investigator")
    event = Episode("hearing", "after", START, (feeling,))
    observations = [Observation(TARGET, event, START)]
    views = []
    results = []
    for version, hour in enumerate((1, 3, 5), start=1):
        cut = START + timedelta(hours=hour)
        learned = derive(TARGET, history(), effects=EFFECTS, expected_cost=0.35,
                         version=version, basis=f"replay-{version}", known_at=cut)
        views.append(learned.perspective)
        report = reflect(TARGET, observations, views, at=cut + timedelta(seconds=1),
                         initial=BASE, baseline=BASE, profile=AI_COMPANION_PACK)
        results.append((learned, report))
    return results


if __name__ == "__main__":
    for learned, result in experiment():
        print(learned.perspective.version, {p.goal: p.weight for p in learned.perspective.priorities},
              "affect", result.valence.score, "value", result.personal_value, "limit", result.cost_limit,
              "repeat", result.would_repeat, result.reason)
