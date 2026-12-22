"""Identical manuscript outcome with and without a personal promise. Synthetic inputs only."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import dataclass, replace
from pathlib import Path

from kristina_brain.preference_change import Position
from kristina_brain.promise_consequences import Result, Study, Valuation, reconstruct
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_responsibility import Acknowledgment, Recall, Situation
from kristina_brain.value_discovery import Comparison

DEMO = runpy.run_path(str(Path(__file__).with_name("self_responsibility.py")))
PREVIOUS, day, hour = DEMO["PREVIOUS"], DEMO["day"], DEMO["hour"]


@dataclass(frozen=True)
class Experiment:
    control: Study
    pledged: Study
    urgent: Situation
    recall: Recall
    account: Acknowledgment
    result: Result
    judgments: tuple[Comparison, ...]
    satisfaction: Valuation
    regret: Valuation


async def experiment() -> Experiment:
    async with PREVIOUS["scenario"]() as scene:
        plan = scene.data.prospects[-1]
        terms = PREVIOUS["proposal"](plan)
        initial = await scene.read(terms, at=hour(plan, 4))
        assert initial.review is not None
        work = PREVIOUS["DEMO"]["choose"](plan.scene, 77, deadline=True)
        ticks = (*scene.data.ticks, Tick(hour(plan, 7), "free"), Tick(hour(plan, 9), "free"),
                 Tick(day(81), "free"), Tick(day(84), "free"))
        data = replace(scene.data, ticks=ticks, observations=(*scene.data.observations, work))
        saved = await scene.engine.memory_source("life", source_id="feedback")
        state = await scene.engine.store.load_fast_state("life")

        async def branch(choice: str) -> Study:
            answer = PREVIOUS["answer"](initial.review, choice)
            return await reconstruct(scene.engine, data, terms=terms, answers=(answer,), before=hour(plan, 13),
                                     at=day(85), forecasts=(scene.forecast,), positions=(scene.acceptance,))

        control, pledged = await branch("decline"), await branch("accept")
        assert await scene.engine.memory_source("life", source_id="feedback") == saved
        assert await scene.engine.store.load_fast_state("life") == state
        urgent = replace(DEMO["situation"](pledged.frame), first_value=0.9, second_value=-0.5)
        recalled = DEMO["recall"](pledged.frame)
        account = DEMO["acknowledge"](pledged.frame, work)
        result = Result("delivery-confirmation", day(78), day(79), work, "chapter-submitted")
        judgments = tuple(PREVIOUS["PREVIOUS"]["review"](f, prefer_actual=True) for f in data.observations)
        author = terms.author
        gain = Valuation("result-view", day(80), day(80), result, author, 1, 0.9, 0.2)
        loss = Valuation("promise-view", day(80), day(80), result, author, 1, 0.3, 0.9, account)
        return Experiment(control, pledged, urgent, recalled, account, result, judgments, gain, loss)


def reconsider(x: Experiment) -> Comparison:
    """Only a new personal comparison can replace a vote for the action."""
    initial = x.judgments[-1]
    return replace(initial, version=2, basis="rethink-choice", at=day(82), known_at=day(82),
                   position=Position(frozenset({initial.case.alternative})))


async def main() -> None:
    x = await experiment()
    for trial, recall, account, values, judgments in (
        (x.control, None, None, (x.satisfaction,), x.judgments),
        (x.pledged, x.recall, x.account, (x.satisfaction,), x.judgments),
        (x.pledged, x.recall, x.account, (x.satisfaction, x.regret), x.judgments),
        (x.pledged, x.recall, x.account, (x.satisfaction, x.regret), (*x.judgments, reconsider(x))),
    ):
        report = trial.evaluate(x.urgent, recall=recall, account=account, result=x.result,
                                comparisons=judgments, valuations=values)
        before, after = report.without_event, report.with_event
        print(report.audit.outcome, "удовлетворение", report.satisfaction, "одобрение", report.approval,
              "сожаление", report.regret, "доверие", before.trust, after.trust,
              "поддержка своих поступков", before.respect, after.respect)


if __name__ == "__main__":
    asyncio.run(main())
