"""Unlabelled synthetic choices, a frozen hypothesis and a separate transfer check."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.preference_change import Position
from kristina_brain.self_appraisal import Action
from kristina_brain.value_discovery import Comparison, Contrast, Facts, Recognition, Study, discover, validate
from kristina_brain.value_learning import Effect, Learned, derive

OWNER = Study("life", "kristina", True)
START = datetime(2000, 1, 1, tzinfo=UTC)


def day(index: int) -> datetime:
    return START + timedelta(days=index)


def episode(index: int, context: str, actual: Facts, other: Facts, preferred: str) -> Comparison:
    at = day(index)
    # Both pleasantness and the other's approval are irrelevant to the screen.
    parts = (Assessment("warmth", 0.7, OWNER.observer), Assessment("warmth", 0.9, "visitor"))
    source = Episode(OWNER.scope, f"event-{index}", at, parts)
    act = Action(source, OWNER.observer, "visitor", True, "a")
    case = Contrast(act, "b", context, True, actual, other)
    review_at = at + timedelta(hours=1)
    return Comparison(case, OWNER.observer, 1, f"note-{index}", review_at, review_at,
                      Position(frozenset({preferred})))


def option(setter: str, minutes: int, attendees: int) -> Facts:
    return (("start_by", setter), ("minutes_left", minutes), ("company", attendees))


def history() -> tuple[Comparison, ...]:
    return (
        episode(1, "writing", option("kristina", 90, 0), option("editor", 40, 3), "a"),
        episode(2, "walking", option("guide", 30, 4), option("kristina", 70, 0), "b"),
        episode(3, "visiting", option("kristina", 60, 1), option("friend", 20, 2), "a"),
        episode(4, "lesson", option("teacher", 80, 0), option("kristina", 15, 5), "b"),
        episode(5, "rehearsal", option("kristina", 10, 6), option("director", 90, 1), "a"),
    )


def next_choice(recognition: Recognition) -> Learned:
    # The competing concern and the new action's impacts are supplied independently.
    fresh = episode(7, "journey", option("kristina", 15, 2), option("driver", 80, 1), "a")
    vote = recognition.as_review(fresh, competing_goal="spare_minutes", history=history())
    target = Action(Episode("life", "next", day(8), ()), "kristina", "host", True, "arrange")
    impacts = [Effect(recognition.goal, 1, 1, 0.8), Effect("spare_minutes", -0.5, -0.5, 0.3)]
    return derive(target, [vote], effects=impacts, expected_cost=0.2, version=1, basis="own-view",
                  known_at=day(9))


if __name__ == "__main__":
    rows = history()
    ambiguous = discover(OWNER, rows, at=day(4))
    print("After three comparisons", ambiguous.candidates)
    frozen = discover(OWNER, rows, at=day(5) - timedelta(hours=1))
    print("After separating the features", frozen.rule)
    checked = validate(frozen, rows, at=day(6))
    print("Out of sample", checked.status, checked.supporting)
    reversal = episode(6, "concert", option("organizer", 25, 3), option("kristina", 60, 1), "a")
    print("Counterexample in a separate branch", validate(frozen, (*rows, reversal), at=day(7)).status)
    # This optional endorsement and name are synthetic inputs, not conclusions of the test.
    named = Recognition(checked, "kristina", "own_schedule", "private-reflection", day(6) + timedelta(hours=1))
    learned = next_choice(named)
    print("New votes only", [v.tradeoff.act.event.event_id for v in learned.evidence])
    print("Relative estimates", {p.goal: p.weight for p in learned.perspective.priorities})
