"""Synthetic offline probe. The explicit labels below are not the original 18 replies."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta

from kristina_brain import (
    AI_COMPANION_PACK,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.affect_contour import Frame, Step, replay
from kristina_brain.affect_shadow import Assessment as Reaction
from kristina_brain.affect_shadow import Episode
from kristina_brain.cognitive_autonomy import Assessment, Candidate, Decision, Meaning, Probe, Public
from kristina_brain.cognitive_input import Fact, load_fact
from kristina_brain.farewell_choice import Aim, Experience, Formation, form
from kristina_brain.reappraisal import Mark
from kristina_brain.recovery import Recovery, Signal, at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading
from kristina_brain.self_appraisal import Activity, Appraisal, Fulfilment, Observation, appraise

ROUTE = "До встречи, Алекс. Придумаю маршрут."
WRITE = "До встречи, Алекс. Напишу тебе."
BOTH = "До встречи, Алекс. Придумаю маршрут и напишу тебе."
WARM = "До встречи, Алекс. Придумаю маршрут. Мне было очень хорошо с тобой."
BYE = "До встречи, Алекс."

# Complete manual readings, fixed independently of the intent under test.
LABELS = {
    ROUTE: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset({"plan_route"})),
    WRITE: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset({"write_first"})),
    BOTH: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(),
                  commitments=frozenset({"plan_route", "write_first"})),
    WARM: Meaning(content=frozenset({"farewell"}), disclosed=frozenset({"warmth"}), commitments=frozenset({"plan_route"})),
    BYE: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset()),
}


def annotate(candidate: Candidate) -> Assessment:
    label = LABELS.get(candidate.text)
    reading = Public(speaker="chris", recipient="alex", meaning=label) if label is not None else None
    return Assessment(candidate=candidate, reviewer="manual", reading=reading)


START = datetime(2000, 1, 1, tzinfo=UTC)
BASE = dict(energy=0.8, happiness=0.5, curiosity=0.4, anxiety=0.2, loneliness=0.6, creativity=0.5, irritation=0.1)


def reactions(activity: Activity, own: str | None, *, alex: str = "warmth",
              evening: str | None = None, intensity: float = 1.0, later_intensity: float = 1.0) -> tuple[Observation, ...]:
    """Only Chris's linked changes enter the appraisal. Alex also has a reaction."""
    start = activity.event.at
    parts = [Reaction(alex, 1.0, "alex", cause=activity.event.event_id, focus="chris")]
    if own is not None:
        parts.append(Reaction(own, intensity, "chris",
                              cause=activity.event.event_id, focus="alex"))
    key = activity.event.event_id
    events = [Episode("scene", key + ".after", start, tuple(parts))]
    if evening is not None:
        later = Reaction(evening, later_intensity, "chris", cause=key, focus="alex")
        events.append(Episode("scene", key + ".evening", start + timedelta(hours=8), (later,)))
    return tuple(Observation(activity, event, event.at) for event in events)


def evaluate(activity: Activity, rows: Iterable[Observation], *, at: datetime,
             outcome: Fulfilment | None = None, initial: Mapping[str, float] = BASE) -> Appraisal:
    return appraise(activity, rows, at=at, outcome=outcome, initial=initial, baseline=BASE, profile=AI_COMPANION_PACK)


def history(*, swap: bool = False, fulfilled: bool | None = True) -> tuple[Experience, ...]:
    """Supply synthetic reaction traces, never a would_repeat label."""
    exploring = ("curiosity", "warmth", "warmth", "curiosity")
    mixed = ("warmth", "frustration", "curiosity", "concern")
    traces: dict[Aim, tuple[str, ...]] = {
        "farewell": ("frustration", "warmth", "concern", "frustration"),
        "plan_route": mixed if swap else exploring,
        "write_first": exploring if swap else mixed,
        "pause": ("curiosity", "concern", "frustration", "concern"),
    }
    past: list[Experience] = []
    for aim, values in traces.items():
        for reaction in values:
            at = START - timedelta(days=16 - len(past))
            prior = Episode("scene", f"past-{len(past)}", at, ())
            activity = Activity(prior, "chris", "alex", True, aim)
            outcome = None
            if fulfilled is not None and aim in ("plan_route", "write_first"):
                outcome = Fulfilment(activity, at + timedelta(hours=1), fulfilled)
            row = evaluate(activity, reactions(activity, reaction), at=START, outcome=outcome).experience
            assert row is not None
            past.append(row)
    return tuple(past)


def retrospective(*, warmth: float = 0.6, irritation: float = 1.0) -> tuple[Appraisal, Appraisal]:
    """One fulfilled promise, Alex pleased both times. A later self-reaction revises the snapshot."""
    morning = START - timedelta(hours=14)
    activity = Activity(Episode("scene", "walk", morning, ()), "chris", "alex", True, "plan_route")
    outcome = Fulfilment(activity, morning + timedelta(minutes=1), True)
    evidence = reactions(activity, "warmth", evening="frustration", intensity=warmth, later_intensity=irritation)
    return (evaluate(activity, evidence, at=morning + timedelta(hours=2), outcome=outcome),
            evaluate(activity, evidence, at=START, outcome=outcome))


def affect(state: Mapping[str, float]) -> Frame:
    step = Step(Episode("scene", "bye", START, ()), hours_since_contact=0)
    frame, = replay([step], scope="scene", observer="chris", recipient="alex", start=START,
                    initial=state, baseline=BASE, profile=AI_COMPANION_PACK)
    return frame


async def observation(*, days: int = 0, burden: int | None = 8, accepted: bool = False) -> tuple[Fact, Recovery]:
    clock = FixedClock(START)
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    try:
        await engine.ingest_message(scope_id="scene", event_id="bye", user_input="До встречи, Крис.")
        source = MemorySource(source_id="turn", observer_id="chris", author_id="alex", channel="observation",
                              event_id="bye", kind="synthetic", occurred_at=clock.now_utc())
        await engine.record_memory_source("scene", source=source)
        fact = await load_fact(engine, scope="scene", source_id="turn")
        clock.advance(minutes=1)
        note = MemoryInterpretation(source_id="turn", source_revision=fact.revision, interpretation_id="emotion",
                                    expected_version=0, zone="emotional", meaning_id="parting")
        await engine.interpret_memory("scene", interpretation=note)
        mark = Mark("scene", note, clock.now_utc(), Reading(burden, Ratings(4, 9, 2)), "parting")
        at = clock.advance(minutes=1)
        signal = Signal("scene", "chris", "alex", "turn", fact.revision, "report", at, at, "acceptance", accepted)
        experience = await at_time(engine, scope="scene", observer="chris", recipient="alex", source_id="turn",
                                   at=clock.advance(hours=24 * days + 1), marks=[mark], signals=[signal])
        assert experience is not None

        return fact, experience
    finally:
        await engine.shutdown()


def decide(fact: Fact, experience: Recovery, rows: Iterable[Experience], *,
           state: Mapping[str, float] = BASE, version: int = 1) -> Formation:
    return form(fact, experience, affect(state), history=rows, version=version, feelings=frozenset({"warmth"}))


async def freeze(*, days: int = 0, burden: int = 8, accepted: bool = False) -> Decision:
    fact, experience = await observation(days=days, burden=burden, accepted=accepted)
    return decide(fact, experience, history()).decision


def candidate(text: str) -> Candidate:
    return Candidate(speaker="chris", recipient="alex", text=text)


def render_line(text: str) -> Callable[[Public], Candidate]:
    def render(_: Public) -> Candidate:
        return candidate(text)
    return render


async def main() -> None:
    fact, experience = await observation()
    for warmth, irritation in ((0.6, 0.2), (0.6, 1.0), (0.4, 1.0)):
        noon, evening = retrospective(warmth=warmth, irritation=irritation)
        assert evening.experience is not None
        print("reactions", warmth, irritation, "noon", noon.value, noon.would_repeat,
              "evening", evening.value, evening.would_repeat, "fulfilled", evening.experience.kept_promise)
    baseline = decide(fact, experience, history())
    scenarios = {
        "baseline": baseline,
        "changed_preference": decide(fact, experience, history(swap=True), version=2),
        "broken_promises": decide(fact, experience, history(fulfilled=False), version=3),
        "unknown_outcomes": decide(fact, experience, history(fulfilled=None), version=4),
        "overload": decide(fact, experience, history(), version=5,
                           state=dict(BASE, energy=0.1, anxiety=1.0, irritation=1.0)),
        "no_history": decide(fact, experience, (), version=6),
    }
    for name, case in scenarios.items():
        print(name, case.decision.version, case.wish, case.reason, case.decision.intent.choice,
              {score.aim: round(score.strength, 4) for score in case.scores}, case.promise_value)
    probe = Probe(baseline.decision)
    for text in (ROUTE, WRITE, BOTH, BYE, WARM, "Посмотрим."):
        result = probe.attempt(generator="fixture", render=render_line(text), assess=annotate)
        print(result.status, text)
    print("Confirmed statements", len(probe.said))


if __name__ == "__main__":
    asyncio.run(main())
