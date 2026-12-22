"""Counterfactuals for one manuscript and its proofreader. All evidence is synthetic."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from datetime import timedelta
from itertools import combinations
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.preference_change import Position
from kristina_brain.promise_consequences import Report
from kristina_brain.repair_intention import GOALS, Forecast, Impact, Option, replay
from kristina_brain.self_appraisal import Action
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_learning import Review, Tradeoff

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("promise_consequences.py")))
day = PREVIOUS["day"]
CLOCK = (Tick(day(88), "free"), Tick(day(92), "free"))


def forecast(memory: Report) -> Forecast:
    assert memory.result is not None
    impact = Impact("proofreader-rework", day(86), day(86), memory.result, "proofreader", True, 0.75)
    options = (Option("reflect", 0.5, 0, 0, 0.04), Option("practice", 0, 0.9, 0, 0.02),
               Option("change-list", 0, 0, 0.8, 0.08))
    return Forecast("repair-estimate", day(87), day(87), memory, impact,
                    impact.result.fact.case.act.observer, 1, options, 0.4, 0.3)


def history(impact: Impact, personal_wins: int = 1) -> tuple[Review, ...]:
    act = impact.result.fact.case.act
    rows: list[Review] = []
    for left, right in combinations(GOALS, 2):
        wins = personal_wins if right == "other" else 1
        for j in range(wins + 1):
            k = len(rows)
            event = Episode(act.event.scope, f"repair-prior-{k}", day(10 + k), ())
            past = Action(event, act.observer, impact.person, act.synthetic, "first")
            trade = Tradeoff(past, "second", left, right, True)
            when = event.at + timedelta(hours=1)
            choice = "first" if j < wins else "second"
            rows.append(Review(trade, act.observer, 1, f"repair-ground-{k}", when, when,
                               Position(frozenset({choice}))))
    return tuple(rows)


async def main() -> None:
    x = await PREVIOUS["experiment"]()
    memory = x.pledged.evaluate(x.urgent, recall=x.recall, account=x.account, result=x.result,
                                comparisons=x.judgments, valuations=(x.satisfaction, x.regret))
    control = x.control.evaluate(x.urgent, result=x.result, comparisons=x.judgments, valuations=(x.satisfaction,))
    row = forecast(memory)
    single = (next(o for o in row.options if o.aim == "change-list"),)
    mixed = tuple(replace(o, relief=0.9) if o.aim == "change-list" else o for o in row.options)
    for label, estimate, wins in (
        ("Три варианта", row, 1),
        ("Другие приоритеты", row, 4),
        ("Двойная польза", replace(row, options=mixed), 1),
        ("Без обещания", replace(forecast(control), options=single), 1),
    ):
        result = replay(estimate.memory, estimate.impact, preferences=history(estimate.impact, wins),
                        forecasts=(estimate,), ticks=CLOCK, at=day(89)).current
        assert result is not None
        print(label, "одобрение", estimate.memory.approval, "сожаление", estimate.memory.regret)
        print({score.aim: round(score.net, 5) for score in result.scores})
        for name, vote in (("выбор", result.full), ("без личной выгоды", result.without_personal_gain),
                           ("без пользы корректору", result.without_other_gain)):
            print(name, vote.selected.aim if vote.selected else vote.reason)


if __name__ == "__main__":
    asyncio.run(main())
