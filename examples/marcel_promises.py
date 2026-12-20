"""One recorded turn. All later confirmations and explanations are synthetic controls."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.commitment_parts import Clause, Statement
from kristina_brain.promises import Event, Record, Term

SCOPE, OBSERVER, PARTNER = "marcel", "kristina", "marcel"
# Annotations supplied by the experiment, not an automatic reading of arbitrary prose.
QUOTES = {
    "wait": "Я не обещаю ждать тебя все десять лет.",
    "explain": "Я обещаю объяснить свой уход.",
    "letters": "Буду посылать тебе письма.",
    "visit": "Я навещу тебя, если посещения разрешат.",
    "call": "Если после освобождения ты первым делом позвонишь мне, я отвечу.",
}


def _statement(text: str, quotes: dict[str, str] | None) -> Statement:
    words = QUOTES if quotes is None else quotes
    if words.keys() != QUOTES.keys():
        raise ValueError("need all five source excerpts")
    return Statement("window", PARTNER, text, (
        Clause("wait", words["wait"], "limit"),
        Clause("explain", words["explain"], "promise", Term("explain_departure")),
        Clause("letters", words["letters"], "mention"),
        Clause("visit", words["visit"], "conditional", Term("visit", "visit_possible")),
        Clause("call", words["call"], "mention"),
    ))


LINES = {
    "trigger": "Подтверждаю, что условие наступило.",
    "kept": "Подтверждаю, что обещание выполнено.",
    "offer": "Предлагаю вместо этого созвониться.",
    "accept": "Я принимаю это предложение.",
    "explain": "Я объясняю свой выбор тем, что мне нужна пауза, поэтому я прекращаю переписку.",
}
CONTROLS = {
    "silence": (),
    "visit": (("visit", "trigger"), ("visit", "kept")),
    "changed": (("visit", "offer"), ("visit", "accept")),
    "explained": (("explain", "explain"), ("explain", "kept")),
    "unconfirmed": (("visit", "trigger"),),
}


def window_cue(text: str, turn: int, *, quotes: dict[str, str] | None = None) -> str:
    """Add this single seal to the cues of the already planned reply."""
    return _statement(text, quotes).cue(SCOPE, OBSERVER, turn)


def _engine(path: Path) -> BrainEngine:
    return BrainEngine(AsyncSQLiteStateStore(path), profile=replace(DEFAULT_PROFILE, memory_routing=True),
                       clock=FixedClock(datetime(2026, 12, 19, tzinfo=UTC)))


def _summary(records: dict[str, Record]) -> dict:
    return {key: dict(status=row.status, original=asdict(row.original), due=asdict(row.due) if row.due else None,
                      pending=row.pending.kind if row.pending else None, events=[e.kind for e in row.history])
            for key, row in records.items()}


async def _append(brain, record, kind, *, evidence="confirmed"):
    brain.clock.advance(minutes=1)
    source = f"control.{kind}"
    event = Event(source, record.origin, kind, record.targets()[kind], LINES[kind],
                  Term("call_instead") if kind == "offer" else None)
    if event.own:
        event = replace(event, source="reply." + source)
    turn = (await brain.store.get_dialogue_state(SCOPE))["revision"]
    cues = record.cues(SCOPE, OBSERVER, turn, event)
    if not cues:
        raise RuntimeError("inadmissible transition")
    if event.own:
        saved = await brain.record_assistant_reply(
            scope_id=SCOPE, reply_id=event.source, reply_text=event.text, memory_cues=cues,
        )
        if not saved["accepted"]:
            raise RuntimeError(saved["reason"])
    else:
        saved = await brain.ingest_message(scope_id=SCOPE, event_id=event.source, user_input=event.text, memory_cues=cues)
        if not saved["event_applied"]:
            raise RuntimeError("duplicate control")
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=event.source, event_id=event.source, observer_id=OBSERVER,
        author_id=OBSERVER if event.own else PARTNER, delivery_id=source if event.own else None,
        channel="reply" if event.own else "observation", kind="statement" if event.own else evidence,
        occurred_at=brain.clock.now_utc(),
    ))
    return event


async def _control(path, statement, name, steps):
    events = ()
    timeline = []
    brain = _engine(path)
    await brain.start()
    try:
        origin = await brain.store.get_memory_entry(SCOPE, statement.source)
        brain.clock.set_utc(datetime.fromisoformat(origin["source"]["occurred_at"]) + timedelta(days=36))
        status, records = await statement.replay(brain, SCOPE, OBSERVER)
        if status != "ok":
            raise RuntimeError(status)
        initial = _summary(records)
        for key, kind in steps:
            evidence = "reported" if name == "unconfirmed" else "confirmed"
            event = await _append(brain, records[key], kind, evidence=evidence)
            events += (event,)
            status, records = await statement.replay(brain, SCOPE, OBSERVER, events)
            timeline.append(dict(step=kind, status=status, records=_summary(records)))
        if status != ("unverified" if name == "unconfirmed" else "ok"):
            raise RuntimeError((name, status))
        journal = json.dumps([statement.text, {c.key: c.quote for c in statement.clauses},
                              [asdict(e) for e in events]], ensure_ascii=False)
        now = brain.clock.now_utc()
    finally:
        await brain.shutdown()

    # Reconstruct from the host's original words and chronological journal, never cached state.
    words, quotes, raw = json.loads(journal)
    restored = tuple(Event(**(e | {"replacement": Term(**e["replacement"]) if e["replacement"] else None}))
                     for e in raw)
    brain = _engine(path)
    brain.clock.set_utc(now + timedelta(days=1))
    await brain.start()
    try:
        check = await _statement(words, quotes).replay(brain, SCOPE, OBSERVER, restored)
        if check != (status, records):
            raise RuntimeError("changed obligation history after restart")
    finally:
        await brain.shutdown()
    return initial, dict(status=status, timeline=timeline, records=_summary(records), restart_equal=True)


async def replay_promises(path: Path, text: str, *, quotes: dict[str, str] | None = None) -> dict:
    """Call after shutdown. Each fictional continuation gets a private copy of the closed SQLite file."""
    statement = _statement(text, quotes)
    controls = {}
    with TemporaryDirectory() as tmp:
        for name, steps in CONTROLS.items():
            db = Path(tmp) / f"{name}.db"
            copyfile(path, db)
            initial, controls[name] = await _control(db, statement, name, steps)
    return dict(source=statement.source, clauses=[asdict(c) for c in statement.clauses], initial=initial,
                simulated_days=36, synthetic_controls=True, controls=controls)
