"""A private question and a later independent choice. Synthetic history, no transport or model."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START
from clarification import observe, send
from reflection import PAIR, engine, seed

from kristina_brain.doubt import DoubtEntry, preview_doubt
from kristina_brain.priority_revision import preview_priority
from kristina_brain.reflection import Decision, prepare_decision, review_decision
from kristina_brain.value_conflicts import Part, Situation

SCOPE = "demo"
EDGE = ("autonomy", "closeness")
# The app estimates the pressure of abandoning one's own plans and a possible gain in contact.
# No score estimates whether a departure would have prevented imprisonment.
TRIP = Situation((Part("stay", (1, 0, 0, 0)), Part("leave", (-1, 0, 0, 1))), 1)


def at(brain, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))


async def first_choice(brain):
    await seed(brain)
    at(brain, 19)
    await observe(brain, "invitation", "Я хочу бежать. Ты со мной?", [], 19)
    at(brain, 20)
    first = await prepare_decision(
        brain, SCOPE, **PAIR, scene_id="escape", delivery_id="refusal", situation=TRIP, plan=("stay",),
    )
    if not await first.is_current(brain, SCOPE, TRIP):
        raise ValueError("stale decision")
    await send(brain, first.delivery_id, "Я остаюсь здесь. Бежать вместе я не готова.", first.delivery_cues(SCOPE), 20)
    at(brain, 21)
    await observe(brain, "stayed", "Ты осталась в городе.",
                  first.execution_cues(SCOPE, executed=first.plan), 21, kind="confirmed")
    # A later event has its own source. The fixture supplies no causal link to the choice.
    at(brain, 1440)
    await observe(brain, "custody", "Ты сейчас в заключении. Я получил твоё письмо.", [], 1440, kind="confirmed")
    at(brain, 2880)
    await observe(brain, "contact", "Наши разговоры стали реже.",
                  first.outcome_cues(SCOPE, effects=(None, None, None, -1)), 2880)
    return first


async def questions(brain, first):
    at(brain, 2881)
    view = await preview_doubt(brain, SCOPE, **PAIR, decision=first, journal=())
    if view.status != "available" or not view.executed or ("leave",) not in view.options:
        raise ValueError("no verified basis for revisiting this decision")
    question = view.note(
        note_id="q1", focus="choice", alternative=("leave",), stance="open",
        drawn_to=("leave",), text="Как же мне хочется сейчас быть с ним. Зря я тогда осталась?",
        imagined="Если бы я тогда уехала с ним, избежала бы я заключения?",
    )
    at(brain, 2882)
    view = await preview_doubt(brain, SCOPE, **PAIR, decision=first, journal=(question,))
    principle = view.note(
        note_id="q2", focus="principle", principle=EDGE, stance="open",
        text="Почему я решила, что близость мешает мне выбирать самой?",
    )
    return question, principle


async def replay(path: Path):
    """A host stores private notes separately. It supplies the later choice explicitly."""
    journal_path = path.with_suffix(".journal.jsonl")
    later_path = path.with_suffix(".later.json")
    if path.exists() or journal_path.exists() or later_path.exists():
        raise FileExistsError("use a fresh directory")
    brain = engine(path)
    await brain.start()
    try:
        first = await first_choice(brain)
        journal = await questions(brain, first)
        with journal_path.open("x", encoding="utf-8") as host:
            for record in (first, *journal):
                print(record.model_dump_json(), file=host)
        await brain.run_sleep_consolidation(SCOPE)
    finally:
        await brain.shutdown()

    brain = engine(path)
    at(brain, 40 * 1440)
    await brain.start()
    try:
        receipt, *entries = journal_path.read_text(encoding="utf-8").splitlines()
        first = Decision.model_validate_json(receipt)
        journal = tuple(DoubtEntry.model_validate_json(row) for row in entries)
        restored = await preview_doubt(brain, SCOPE, **PAIR, decision=first, journal=journal)
        if restored.status != "open" or restored.entries != journal:
            raise ValueError("private question did not survive the restart")
        # Independent continuation of precisely the same private history. Never append
        # this control to the other branch, or treat a wish as an automatic revision.
        kept = restored.note(
            note_id="stay", focus="choice", drawn_to=("leave",), stance="stand_by",
            text="Я до сих пор хочу быть рядом с ним. И всё же тогда я бы осталась.",
        )
        retained = await preview_doubt(brain, SCOPE, **PAIR, decision=first, journal=(*journal, kept))
        reconsidered = restored.note(
            note_id="q3", focus="choice", alternative=("leave",), drawn_to=("leave",), stance="would_change",
            text="Теперь я бы уехала вместе с ним. Я не знаю, как это повлияло бы на приговор.",
        )
        journal = (*journal, reconsidered)
        changed = await preview_doubt(brain, SCOPE, **PAIR, decision=first, journal=journal)
        if changed.status != "would_change":
            raise ValueError("missing private revision")
        with journal_path.open("a", encoding="utf-8") as host:
            print(reconsidered.model_dump_json(), file=host)
        # The second invitation is a different event. This time it concerns a visit after release.
        minute = 365 * 1440
        at(brain, minute)
        await observe(brain, "invitation2", "Теперь ты на свободе. Поедем вместе навестить сестру?", [], minute)
        at(brain, minute + 1)
        priority = await preview_priority(
            brain, SCOPE, **PAIR, history=(first,), scene_id="visit", situation=TRIP,
        )
        second = await prepare_decision(
            brain, SCOPE, **PAIR, scene_id="visit", delivery_id="accept", situation=TRIP,
            plan=("leave",), priority=priority, history=(first,),
        )
        if not await second.is_current(brain, SCOPE, TRIP):
            raise ValueError("stale new choice")
        later_path.write_text(second.model_dump_json(), encoding="utf-8")
        await send(brain, second.delivery_id, "На этот раз я поеду с тобой.", second.delivery_cues(SCOPE), minute + 1)
        old = await review_decision(brain, SCOPE, first)
        new = await review_decision(brain, SCOPE, second)
        if not old.appraisal or old.status != "ok" or new.status != "unexecuted":
            raise ValueError("a later choice cannot change the earlier observation or prove a departure")
        return {
            "first": dict(plan=first.plan, signal=old.appraisal.signal, unknown=old.appraisal.unknown, sources=old.sources),
            "restart": restored.status,
            "continuations": [restored.status, retained.status, changed.status],
            "without_priority": restored.without_priority(TRIP, EDGE),
            "private": dict(stance=changed.status, entries=[
                dict(note_id=row.note_id, focus=row.focus, stance=row.stance) for row in journal
            ]),
            "next": dict(recommended=priority.recommended, selected=second.plan, execution=new.status,
                         priorities=second.priorities, decisive=second.decisive),
        }
    finally:
        await brain.shutdown()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "doubt.db")), ensure_ascii=False, indent=2))
