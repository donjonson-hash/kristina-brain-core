"""One theatre story on fresh SQLite copies. All events and both decisions are fixtures.

The old hall closures alternate in outcome. The no-history control receives the
same observations but has no scored expectations. All choices remain private
until a separate prompted return in the positive control.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import EVENTS, START, deliver
from future_self import CASE, choose
from initiative_after_rest import AT, PROFILE, SCOPE, schedule
from recovery_choice import FIRST, scripted, stimulus
from return_to_work import NEXT, OPENING, TITLE

from kristina_brain import Appraisal, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.future_self import preview_future
from kristina_brain.initiative import WorkTrace
from kristina_brain.intention_cost import Prices
from kristina_brain.interaction import Context, ForecastLink, Settings
from kristina_brain.interaction_context import Scene
from kristina_brain.return_to_work import begin_return
from kristina_brain.value_conflicts import CLAIMS, Part, Situation, priority_claim

STANDARD = Prices()
PAST = (1, 0) * 12
LINK = ForecastLink(expectation_id="hall", source_id="source.flood", condition="hall", yes="open", no="cancelled")


# The host supplies the forecast effects of both plans. The relative priority
# comes from two distinct episodes, as does each of the four value claims.
SCENE = Scene(
    "friend", "theatre", "call", "Я сама решу за подругу, кому позвонить.",
    Situation((Part("override", (-1, 0, 1, 0)), Part("ask_preference", (1, 0, 0, 0))), capacity=1),
)
EPISODES = (
    ("Я оставила актрисе выбор роли.", "Я предоставила режиссёру выбор постановки."),
    ("Я рассказала редактору о задержке.", "Я признала ошибку перед костюмером."),
    ("Я принесла рабочим горячий чай.", "Я помогла соседке перенести декорации."),
    ("Я позвонила отцу после спектакля.", "Я поговорила с сестрой после премьеры."),
    ("Я вернула подруге право выбрать врача.", "Я оставила музыканту выбор помощника."),
)


async def experience(brain):
    minute = (AT - START) // timedelta(minutes=1) - 62
    lines = list(EVENTS[:2])
    for episodes, claim in zip(EPISODES, (*CLAIMS, priority_claim("autonomy", "care")), strict=True):
        lines.extend(f"{episode} Я поняла, что {claim}." for episode in episodes)
    for i, line in enumerate(lines, minute + 1):
        brain.clock.set_utc(START + timedelta(minutes=i))
        await deliver(brain, i, line)


async def record(brain, event):
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=f"source.{event}", event_id=event, observer_id="writer", author_id="theatre",
        channel="observation", kind="observed", occurred_at=brain.clock.now_utc(),
    ))


async def seed(brain, statement, history):
    await experience(brain)
    for i, opened in enumerate(PAST):
        start, end = f"closure.{i}", f"outcome.{i}"
        for event, words in ((start, "Перед репетицией зал закрыт."),
                             (end, "К репетиции зал открыли." if opened else "Зал остался закрыт.")):
            brain.clock.advance(minutes=1)
            turn = await brain.ingest_message(
                scope_id=SCOPE, event_id=event, user_input=words,
                explicit_appraisal=Appraisal("neutral", 0.1, words, "keep", "театр", ""),
            )
            if not turn["event_applied"]:
                raise RuntimeError("duplicate observation")
            await record(brain, event)
            if history and event == start:
                await brain.open_expectation(
                    SCOPE, expectation_id=start, source_event_id=start, key="hall", prediction=0.5,
                )
            elif history:
                await brain.resolve_expectation(
                    SCOPE, expectation_id=start, outcome_event_id=end,
                    outcome="occurred" if opened else "did_not_occur",
                )

    writings, pledges = {}, {}
    minute = (AT - START) // timedelta(minutes=1) - 1
    await choose(brain, CASE, writings, pledges, statement, "season", minute)
    brain.clock.set_utc(AT)
    await stimulus(brain, "flood", FIRST)
    await record(brain, "flood")
    await brain.open_expectation(SCOPE, expectation_id="hall", source_event_id="flood", key="hall", prediction=0.5)
    draft = await brain.save_artifact(scope_id=SCOPE, artifact_id="story", title=TITLE, excerpt=OPENING)
    task = await schedule(brain, SCOPE, draft)
    if task is None:
        raise RuntimeError("missing writing task")
    fast = await brain.store.load_fast_state(SCOPE)
    fast["state"]["curiosity"] = 0.75
    await brain.store.save_fast_state_atomic(SCOPE, fast)
    state = await brain.homeostasis.load_state(SCOPE)
    state.energy.v_cognitive = 0.965
    await brain.homeostasis.save_state(SCOPE, state)
    return writings, pledges, draft, task


async def verify_control(brain, cycle, frame, draft, task):
    ticket = await cycle.decide_return(frame, scripted(action="return"), context="Рассказ остался на первом абзаце.")
    if ticket.status != "ready" or await brain.store.planned_intention(SCOPE) != task:
        raise RuntimeError("readiness must leave the original job waiting")
    claim = await begin_return(brain, SCOPE, ticket)
    if claim.intention_id != task.intention_id or await brain.get_artifacts(SCOPE) != [draft]:
        raise RuntimeError("the claim must neither write nor replace the draft")
    text = OPENING + "\n\n" + NEXT
    saved = await brain.save_artifact(scope_id=SCOPE, artifact_id=draft.artifact_id, title=TITLE, excerpt=text)
    if not await brain.intentions.complete(
        claim.intention_id, result={"artifact_id": draft.artifact_id}, scope_id=SCOPE, only_active=True,
    ):
        raise RuntimeError("could not complete the claimed job")
    stored, = await brain.get_artifacts(SCOPE)
    proof = await cycle.verify_work(WorkTrace(ticket, claim, saved))
    if (stored != saved or stored.excerpt != text or not proof.verified_work
            or proof.initiative or proof.turn_changed or proof.origin != "prompted"):
        raise RuntimeError("prompted work was not verified correctly")
    return {"origin": proof.origin, "verified_work": proof.verified_work, "initiative": proof.initiative}


async def trial(statement="notice", *, history=True, prices=STANDARD, worker=False):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "story.db"
        clock = FixedClock(AT - timedelta(minutes=62))
        brain = BrainEngine(AsyncSQLiteStateStore(path), profile=PROFILE, clock=clock)
        await brain.start()
        try:
            writings, pledges, draft, task = await seed(brain, statement, history)
            config = Settings(context=Context(question=CASE, writings=writings, pledges=pledges, scene=SCENE),
                              prices=prices, link=LINK, seed=17)
            contact = await brain.store.get_proactive_contact(SCOPE)
            outbound = await brain.store.get_proactive_schedule(SCOPE)
            memory = await brain.store.get_expectation_state(SCOPE)
            cycle = await brain.interaction(SCOPE, observer_id="writer", settings=config)
            initial = cycle.initial.perspective
            original = initial.future
            value_plan = initial.values.result.recommended
            proposal = initial.alternatives.suggested
            if value_plan != ("ask_preference",) or not proposal or proposal.strategy != value_plan[0]:
                raise RuntimeError("the value comparison and generated alternative diverged")
            if (original is None or original.status != "ok" or len(original.records) != int(statement != "limit")
                    or any(r.status != "active" for r in original.records)):
                raise RuntimeError("incomplete opening journal")
            pause = await cycle.recover(scripted(action="pause", minutes=30), context=FIRST)
            if pause.return_status != "resting" or cycle.initial.outlook is not None or pause.outlook is not None:
                raise RuntimeError("writing task was not paused")

            transitions, trace, forecasts = [], [], []
            imagery = set()
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                version = db.execute("PRAGMA data_version").fetchone()
                for minute in range(33):
                    clock.set_utc(AT + timedelta(minutes=30 + minute))
                    frame = await cycle.observe()
                    if (frame.reading is None or frame.status in ("stale", "closed")
                            or frame.return_status != "pending" or frame.perspective != initial):
                        raise RuntimeError("interrupted window, censored job or changed commitment")
                    view, intent = frame.reading.impulse, frame.reading.intention
                    trace.append(view)
                    if frame.imagination is not None:
                        imagery.add(frame.imagination.status)
                    quote = frame.assessment
                    state = [view.focus or view.status, frame.status, quote.reason if quote else None,
                             intent.operation if intent else None]
                    if not transitions or transitions[-1][1:] != state:
                        transitions.append([minute, *state])
                    if frame.outlook is not None:
                        result = frame.outlook
                        if result.original != 0.5 or (intent is None and result.probability != result.original):
                            raise RuntimeError("a private forecast changed without an intention")
                        risks = {risk.proposal: round(risk.blocked, 6) for risk in result.risks}
                        state = [result.original, round(result.probability, 6), risks]
                        if not forecasts or forecasts[-1][1:] != state:
                            forecasts.append([minute, *state])
                if db.execute("PRAGMA data_version").fetchone() != version:
                    raise RuntimeError("passive observation wrote to SQLite")

            if (await brain.store.planned_intention(SCOPE) != task or await brain.get_artifacts(SCOPE) != [draft]
                    or await brain.store.get_expectation_state(SCOPE) != memory
                    or await brain.store.get_proactive_contact(SCOPE) != contact
                    or await brain.store.get_proactive_schedule(SCOPE) != outbound):
                raise RuntimeError("work, evidence or outreach changed before the return choice")
            control = await verify_control(brain, cycle, frame, draft, task) if worker else None
            after = await preview_future(brain, SCOPE, observer_id="writer", question=CASE, decisions=(),
                                         writings=writings, pledges=pledges)
            if after != original:
                raise RuntimeError("the theatre journal changed")
            # A fresh engine checks durable facts, never a continuation of the private watch.
            tasks = await brain.store.list_intentions(SCOPE)
            expected = await brain.get_artifacts(SCOPE)
            await brain.shutdown()
            brain = BrainEngine(AsyncSQLiteStateStore(path), profile=PROFILE, clock=clock)
            await brain.start()
            restarted = await brain.interaction(SCOPE, observer_id="writer", settings=config)
            if (restarted.initial.perspective != initial or restarted.initial.reading is not None
                    or await brain.store.list_intentions(SCOPE) != tasks or await brain.get_artifacts(SCOPE) != expected
                    or await brain.store.get_proactive_contact(SCOPE) != contact
                    or await brain.store.get_proactive_schedule(SCOPE) != outbound):
                raise RuntimeError("restart changed the journal, original work or contact state")
            return {
                "values": value_plan, "alternative": proposal.strategy, "restart_verified": True,
                "statement": statement, "active_promises": len(original.records),
                "scored_history": len(PAST) if history else 0, "prices": [prices.review, prices.compare],
                "imagination": sorted(imagery), "transitions": transitions, "outlook": forecasts,
                "before_return": frame.return_status, "work_control": control,
            }, trace
        finally:
            await brain.shutdown()


async def replay():
    runs, traces = {}, {}
    for name, options in (
        ("notice", {}), ("no_promise", {"statement": "limit"}), ("season", {"statement": "fixed"}),
        ("expensive", {"prices": Prices(0.02, 0.02)}), ("no_history", {"history": False}),
        ("prompted_work", {"worker": True}),
    ):
        runs[name], traces[name] = await trial(**options)
    base = traces["notice"]
    if not any(t[2] == "formed" for t in runs["notice"]["transitions"]) or len(runs["notice"]["outlook"]) < 2:
        raise RuntimeError("missing private forecast revision")
    for name, reason in (("expensive", "no_gain"), ("no_history", "no_history")):
        if any(t[4] for t in runs[name]["transitions"]) or not any(t[3] == reason for t in runs[name]["transitions"]):
            raise RuntimeError(f"invalid {name} control")
    if traces["expensive"] != base or traces["prompted_work"] != base:
        raise RuntimeError("a price or later work choice altered attention")
    if runs["notice"] != runs["prompted_work"] | {"work_control": None}:
        raise RuntimeError("the later worker changed pre-choice observations")
    return {
        "mode": "scripted_theatre", "pause_minutes": 30, "readings_per_run": len(base),
        "transition_columns": ["minute", "focus_or_status", "status", "assessment", "operation"],
        "outlook_columns": ["minute", "original_p", "projected_p", "blocked_by_proposal"],
        "matches_notice": {name: {
            "attention": [(v.focus, v.status, v.candidates) for v in trace]
                         == [(v.focus, v.status, v.candidates) for v in base],
            "resources": [(v.energy, v.pressure, v.curiosity) for v in trace]
                         == [(v.energy, v.pressure, v.curiosity) for v in base],
        } for name, trace in traces.items()},
        "passive_sqlite_changes": 0, "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
