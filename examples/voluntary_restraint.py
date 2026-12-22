"""One permitted intervention, alternate estimates and personal histories. Synthetic only."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.preference_change import Position
from kristina_brain.repair_boundaries import Proposal, View
from kristina_brain.self_appraisal import Action
from kristina_brain.value_learning import Review, Tradeoff
from kristina_brain.voluntary_restraint import Contrast, Outlook, replay

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("repair_boundaries.py")))
day = PREVIOUS["day"]


def outlook(p: Proposal) -> Outlook:
    view = View(p, PREVIOUS["boundary"](p, "allow"), PREVIOUS["accept"](p))
    return Outlook("effects-on-proofreader", day(91), day(91), p.parties.sender, 1, view,
                   True, True, Contrast(0.30, 0.30), Contrast(-0.60, -0.60))


def history(p: Proposal, wellbeing_wins: int = 3) -> tuple[Review, ...]:
    pair = p.parties
    rows = []
    for i in range(6):
        event = Episode(pair.scope, f"prior-assistance-{i}", day(40 + i), ())
        act = Action(event, pair.sender, pair.recipient, pair.synthetic, "reduce-effort")
        trade = Tradeoff(act, "leave-control", "wellbeing", "agency", True)
        at = event.at + timedelta(hours=1)
        choice = act.aim if i < wellbeing_wins else trade.alternative
        rows.append(Review(trade, pair.sender, 1, f"prior-review-{i}", at, at, Position(frozenset({choice}))))
    return tuple(rows)


async def main() -> None:
    timeline = PREVIOUS["source"](await PREVIOUS["experiment"]())
    p = PREVIOUS["propose"](timeline)
    row = outlook(p)
    selected = p.intention.full.selected
    assert selected and row.view.contact and row.view.assistance
    print(selected.aim, round(selected.net, 3), row.view.permission)
    for label, estimate, wins in (
        ("Основной опыт", row, 3),
        ("Без влияния на самостоятельность", replace(row, agency=Contrast(0, 0)), 3),
        ("Другая история", row, 5),
        ("Противоположные исходы возможны", replace(row, agency=Contrast(-0.6, 0)), 3),
        ("Нет возможности", replace(row, available=False), 3),
    ):
        report = replay(timeline, p, contacts=(row.view.contact,), assistance=(row.view.assistance,),
                        preferences=history(p, wins), outlooks=(estimate,))
        result = report.current
        assert result is not None
        margin = result.margin
        print(label, (round(margin.low, 3), round(margin.high, 3)) if margin else None,
              report.choice or result.reason)


if __name__ == "__main__":
    asyncio.run(main())
