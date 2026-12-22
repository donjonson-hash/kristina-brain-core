"""Synthetic proofreader example, with no transport or model calls."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from pathlib import Path
from typing import Literal

from kristina_brain.repair_boundaries import (
    Answer,
    Assistance,
    Choice,
    Contact,
    Proposal,
    Report,
    View,
    replay,
)
from kristina_brain.repair_intention import Forecast, Timeline
from kristina_brain.repair_intention import replay as repair
from kristina_brain.self_inquiry import Tick

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("repair_intention.py")))
day = PREVIOUS["day"]
CLOCK = (Tick(day(93), "free"), Tick(day(98), "free"))


async def experiment() -> Forecast:
    x = await PREVIOUS["PREVIOUS"]["experiment"]()
    memory = x.pledged.evaluate(x.urgent, recall=x.recall, account=x.account, result=x.result,
                                comparisons=x.judgments, valuations=(x.satisfaction, x.regret))
    row: Forecast = PREVIOUS["forecast"](memory)
    return row


def source(row: Forecast, cut: int = 100, *, later: tuple[Forecast, ...] = (), wins: int = 1,
           ticks: tuple[Tick, ...] = CLOCK) -> Timeline:
    return repair(row.memory, row.impact, preferences=PREVIOUS["history"](row.impact, wins),
                  forecasts=(row, *later), ticks=(Tick(day(88), "free"), *ticks), at=day(cut))


def propose(timeline: Timeline) -> Proposal:
    assert timeline.current is not None
    return Proposal("share-list", day(89), day(89), timeline.current, "editor-inbox", "changes-v1")


def boundary(p: Proposal, stance: Literal["allow", "decline"]) -> Contact:
    return Contact("contact-position", day(86), day(86), p.parties.recipient, 1, p.parties, stance,
                   p.channel if stance == "allow" else None)


def accept(p: Proposal) -> Assistance:
    return Assistance("accept-list", day(90), day(90), p.parties.recipient, 1, p, "allow")


def answer(view: View, choice: Choice) -> Answer:
    return Answer("personal-answer", day(91), day(91), view.proposal.parties.sender, 1, view, choice, True)


def show(label: str, report: Report) -> None:
    selected = report.view.proposal.intention.full.selected
    assert selected is not None
    choice = report.current.answer.choice if report.current else "undecided"
    print(label, selected.aim, round(selected.net, 2), report.view.permission, choice, report.compatible)


async def main() -> None:
    timeline = source(await experiment())
    p = propose(timeline)
    yes, no, aid = boundary(p, "allow"), boundary(p, "decline"), accept(p)
    show("Нет ответа", replay(timeline, p))
    for contact in (no, yes):
        initial = replay(timeline, p, contacts=(contact,), assistance=(aid,))
        show("Без решения автора", initial)
        for choice in ("refrain", "proceed"):
            reply = answer(initial.view, choice)
            show("Личный выбор", replay(timeline, p, contacts=(contact,), assistance=(aid,),
                                         answers=(reply,)))
    first = answer(View(p, yes, aid), "proceed")
    withdrawn = replace(aid, version=2, basis="stop", at=day(94), known_at=day(94), stance="withdraw")
    renewed = replace(aid, version=3, basis="new-consent", at=day(95), known_at=day(95))
    for positions in ((aid, withdrawn), (aid, withdrawn, renewed)):
        show("Пересмотр", replay(timeline, p, contacts=(yes,), assistance=positions, answers=(first,)))


if __name__ == "__main__":
    asyncio.run(main())
