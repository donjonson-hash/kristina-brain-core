"""Forecast using prefixes only. Score separately with --score after the predictions are frozen."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import timedelta
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from initiative_after_rest import AT, PROFILE, SCOPE

from kristina_brain import Appraisal, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.intention_cost import Prices, alternatives, begin_cost_study
from kristina_brain.private_intention import begin_deliberation
from kristina_brain.respite import choose_respite, preview_respite

ROOT = Path(__file__).resolve().parents[1] / "docs" / "experiments"
PREFIX = "2026-12-20-cost-"
DIGEST = "623d1b1bb596b3881dabb9ae0ce7531d13f47fdcd9982a7edb88a871fe65e583"
BASIS, COMPARE, KEEP = "review_basis", "compare_outcomes", "defer"


def load(name):
    return json.loads((ROOT / f"{PREFIX}{name}.json").read_text(encoding="utf-8"))


async def seed(brain, past, p, energy):
    async def record(event, current=False):
        brain.clock.advance(minutes=1)
        words = "У пристани ждут рейс." if current else "Сводка с пристани."
        await brain.ingest_message(
            scope_id=SCOPE, event_id=event, user_input=words,
            explicit_appraisal=Appraisal("concern" if current else "neutral", 0.75 if current else 0.1,
                                         words, "keep", "pier", ""),
        )
        await brain.record_memory_source(SCOPE, source=MemorySource(
            source_id=f"src.{event}", event_id=event, observer_id="writer", author_id="port",
            channel="observation", kind="observed", occurred_at=brain.clock.now_utc(),
        ))

    for i in range(len(past) + 1):
        event = f"start.{i}"
        await record(event, i == len(past))
        await brain.open_expectation(SCOPE, expectation_id=event, source_event_id=event, key="arrival", prediction=p)
        if i < len(past):
            await record(f"end.{i}")
            await brain.resolve_expectation(SCOPE, expectation_id=event, outcome_event_id=f"end.{i}",
                                            outcome="occurred" if past[i] else "did_not_occur")
    fast = await brain.store.load_fast_state(SCOPE)
    fast["state"]["curiosity"] = 0.75
    await brain.store.save_fast_state_atomic(SCOPE, fast)
    state = await brain.homeostasis.load_state(SCOPE)
    state.energy.v_cognitive = energy
    await brain.homeostasis.save_state(SCOPE, state)
    return await choose_respite(brain, SCOPE, await preview_respite(brain, SCOPE), minutes=30)


async def trial(bits, *, p=0.5, energy=0.965, grid=False, rates=None):
    past = tuple(map(int, bits))
    if len(past) != 24 or set(past) - {0, 1}:
        raise ValueError("expected exactly 24 past outcomes")
    if rates is None:
        rates = [Prices(a, b) for a, b in product((0.001, 0.012), (0.002, 0.012))] if grid else [Prices()]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trial.db"
        brain = BrainEngine(AsyncSQLiteStateStore(path), profile=PROFILE, clock=FixedClock(AT - timedelta(minutes=49)))
        await brain.start()
        try:
            pause = await seed(brain, past, p, energy)
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                version = db.execute("PRAGMA data_version").fetchone()
                baseline = await begin_deliberation(brain, pause, observer_id="writer")
                studies = [await begin_cost_study(brain, pause, observer_id="writer", prices=r) for r in rates]
                decisions = [{} for _ in rates]
                old, trace = None, []
                for minute in range(33):
                    brain.clock.set_utc(pause.until + timedelta(minutes=minute))
                    reference = await baseline.observe(brain)
                    if reference.status in ("closed", "stale"):
                        raise RuntimeError("interrupted observation")
                    trace.append(reference.impulse)
                    if reference.status == "formed" and old is None:
                        old = reference.intention.operation
                    for study, result in zip(studies, decisions, strict=True):
                        row = await study.observe(brain)
                        if row.impulse != reference.impulse:
                            raise RuntimeError("different attention or capacity")
                        choice = study.assessment(row)
                        if choice.reason == "no_history":
                            raise RuntimeError("missing expected history")
                        if minute == 8:
                            if not choice.quotes:
                                raise RuntimeError("no focused comparison at minute eight")
                            result["at_8"] = {
                                "reason": choice.reason, "capacity": round(choice.capacity, 6),
                                "weight": round(choice.weight, 6), "defer_loss": round(choice.defer_loss, 6),
                                "loss": [round(q.loss, 6) for q in choice.quotes],
                                "net": [round(q.net, 6) for q in choice.quotes],
                                "affordable": [q.affordable for q in choice.quotes],
                            }
                        if row.status == "formed" and "minute" not in result:
                            result.update(operation=row.intention.operation, minute=minute)
                if db.execute("PRAGMA data_version").fetchone() != version:
                    raise RuntimeError("observer changed the database")
            for result, rate in zip(decisions, rates, strict=True):
                result.setdefault("operation", KEEP)
                result.update(prices=[rate.review, rate.compare])
            a, b = alternatives(past)
            return {"old": old or KEEP, "probabilities": {KEEP: p, BASIS: a, COMPARE: b}, "arms": decisions}, trace
        finally:
            await brain.shutdown()


async def forecast():
    prefixes = load("prefixes")
    if len(prefixes) != 12 or len({x["id"] for x in prefixes}) != 12 or any(set(x) != {"id", "past"} for x in prefixes):
        raise ValueError("expected 12 masked trials")
    blind = {}
    for x in prefixes:
        blind[x["id"]] = (await trial(x["past"]))[0]
    controls = {}
    for name, bits in (("constant", "1" * 24), ("alternating", "01" * 12)):
        controls[name] = (await trial(bits, grid=True))[0]
    yes, a = await trial("1" * 24, p=0.8)
    no, b = await trial("0" * 24, p=0.8)
    if a != b:
        raise RuntimeError("outcome contrast changed the current impulse")
    controls.update(usually_right=yes, usually_wrong=no, reduced=(await trial("01" * 12, energy=0.60))[0])
    return {"blind": blind, "controls": controls}


def score():
    path = ROOT / f"{PREFIX}outcomes.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("outcomes differ from frozen set")
    answers = load("outcomes")
    if [{"id": x["id"], "past": x["past"]} for x in answers] != load("prefixes"):
        raise ValueError("unexpected order or prefix")
    frozen = load("forecasts")["blind"]
    if len(answers) != 12 or set(frozen) != {x["id"] for x in answers}:
        raise ValueError("unmatched predictions")
    costs = {KEEP: 0, BASIS: 24 * 0.001, COMPARE: 23 * 0.002}
    report = {}
    for policy in ("cost", "previous", KEEP, BASIS, COMPARE):
        decisions, errors = [], []
        for case in answers:
            row = frozen[case["id"]]
            op = {"cost": row["arms"][0]["operation"], "previous": row["old"]}.get(policy, policy)
            decisions.append(op)
            errors.append((row["probabilities"][op] - case["next"]) ** 2)
        report[policy] = {"choices": dict(Counter(decisions)), "brier": round(fmean(errors), 6),
                          "mean_effort": round(fmean(costs[d] for d in decisions), 6)}
    return report


if __name__ == "__main__":
    print(json.dumps(score() if sys.argv[1:] == ["--score"] else asyncio.run(forecast()), indent=2))
