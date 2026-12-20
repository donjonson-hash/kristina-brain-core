"""Check provenance, absence of hindsight and the effect of a new decision context."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain import reflection as rf

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-reflection.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "reflection.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["seed"](brain)
        yield brain
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda c: c["id"])
def test_signal_and_opportunities_are_independent(case):
    chosen = tuple(case["chosen"])
    observed = tuple(case["observed"])
    alternatives = tuple(map(tuple, case["alternatives"]))
    result = rf.appraise(chosen, observed, alternatives)
    assert result.signal == case["expected"]
    assert list(result.better_forecasts) == case["better"]
    # Changing the actual result cannot make a previously dominated plan look better in hindsight.
    assert rf.appraise(chosen, (0, 0, 0, 0), alternatives).better_forecasts == result.better_forecasts
    assert rf.appraise(chosen, observed, ()).signal == result.signal


async def test_two_confirmed_decisions_reopen_a_question_after_sleep(tmp_path, demo):
    rows = await demo["replay"](tmp_path / "journal.db")
    assert rows["statement"]["status"] == "unexecuted"
    assert rows["executed"]["appraisal"]["signal"] == "pending"
    assert rows["partial"]["appraisal"]["unknown"] == ("closeness",)
    assert not rows["partial"]["seek"] and not rows["partial"]["tensions"]
    assert rows["complete"]["appraisal"]["shortfalls"] == ("closeness",)
    assert rows["complete"]["missed"] == ()
    assert rows["one_case"]["status"] == "insufficient"
    assert rows["restart"] == rows["two_cases"]
    assert rows["restart"]["original"] == (("stay",),)
    assert rows["restart"]["possible"] == (("fly",), ("stay",))
    assert rows["new_opportunity"]["possible"] == (("stay", "call"),)
    assert rows["reminder"] == [False, False, True, False]


async def test_recommendation_is_not_the_choice_and_a_draft_is_not_a_commitment(tmp_path, demo):
    async with session(demo, tmp_path / "choice.db") as brain:
        decision = await demo["choose"](brain, 1, situation=demo["COMBINE"])
        assert not await decision.is_current(brain, "demo", demo["COMBINE"])
        with pytest.raises(ValueError):
            decision.execution_cues("demo", executed=("stay", "call"))
        await demo["confirm"](brain, decision, 1)
        await demo["outcome"](brain, decision, 1)
        before = await brain.store.get_expectation_state("demo")
        result = await rf.review_decision(brain, "demo", decision)
        assert result.missed == (("stay", "call"),)
        assert result.observed == demo["MIXED"] and result.appraisal.signal == "mixed"
        draft = await rf.draft_intention(brain, "demo", decision)
        assert draft.focus == ("closeness",) and draft.partner == "kris"
        assert before == await brain.store.get_expectation_state("demo")
        assert not await demo["recalled"](brain, draft.key)


@pytest.mark.parametrize("fault", ["unconfirmed", "dream", "wrong_author", "out_of_order", "no_execution"])
async def test_unverified_execution_or_outcome_cannot_become_a_lesson(fault, tmp_path, demo):
    async with session(demo, tmp_path / "reject.db") as brain:
        d = await demo["choose"](brain, 1)
        if fault != "no_execution":
            await demo["observe"](brain, "act", "Поступок", d.execution_cues("demo", executed=d.plan),
                                  21, kind="observed" if fault == "unconfirmed" else "confirmed")
        await demo["observe"](brain, "effect", "Следствие", d.outcome_cues("demo", effects=demo["MIXED"]),
                              19 if fault == "out_of_order" else 22,
                              author="someone" if fault == "wrong_author" else "kris",
                              kind="dream" if fault == "dream" else "observed")
        result = await rf.review_decision(brain, "demo", d)
        assert result.status == "unverified" and not result.appraisal
        assert await rf.draft_intention(brain, "demo", d) is None


async def test_frozen_forecast_and_contradiction(tmp_path, demo):
    async with session(demo, tmp_path / "seal.db") as brain:
        d = await demo["choose"](brain, 1)
        await demo["confirm"](brain, d, 1)
        await demo["outcome"](brain, d, 1)
        result = await rf.review_decision(brain, "demo", d)
        assert await result.is_current(brain, "demo", d)
        for update in (dict(forecast=demo["MIXED"]), dict(alternatives=()), dict(scene_id="changed"),
                       dict(partner_id="other"), dict(plan=("fly",))):
            altered = d.model_copy(update=update)
            assert (await rf.review_decision(brain, "demo", altered)).status == "unverified"
        assert not await result.is_current(brain, "other", d)
        await demo["observe"](brain, "different", "Другое свидетельство",
                              d.outcome_cues("demo", effects=(None, None, None, 1)), 23)
        assert (await rf.review_decision(brain, "demo", d)).status == "conflict"
        assert not await result.is_current(brain, "demo", d)


async def test_same_case_cherry_picking_or_retracted_source_cannot_reopen_choice(tmp_path, demo):
    async with session(demo, tmp_path / "pair.db") as brain:
        decisions = []
        for n in (1, 2, 3):
            d = await demo["choose"](brain, n, scene=f"episode{n}")
            await demo["confirm"](brain, d, n)
            await demo["outcome"](brain, d, n, (1, 1, 0, 1) if n == 2 else demo["MIXED"])
            decisions.append(d)
        a, b, c = decisions
        # The third receipt is at minute 60, its confirmation and effect at 61 and 62.
        assert (await rf.review_decision(brain, "demo", c)).status == "unverified"
        brain.clock.advance(minutes=2)
        for pair in ((a, c), (c, c), (a, b), (c, b)):
            assert (await demo["later"](brain, pair)).status == "unverified"
        result = await demo["later"](brain, (b, c))
        assert result.status == "ok" and not result.reconsider and result.recommended == ("stay",)
        source = (await brain.store.get_memory_entry("demo", "outcome3"))["source"]
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id=source["source_id"], source_revision=source["revision"], zone="semantic",
            interpretation_id="withdraw", meaning_id=None, expected_version=1,
        ))
        assert (await demo["later"](brain, (b, c))).status == "unverified"


async def test_reset_during_join_invalidates_observations(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as brain:
        d = await demo["choose"](brain, 1)
        await demo["confirm"](brain, d, 1)
        await demo["outcome"](brain, d, 1)
        inspect = rf._review

        async def reset(*args, **kwargs):
            result = await inspect(*args, **kwargs)
            await brain.clear_expectations("demo")
            return result

        monkeypatch.setattr(rf, "_review", reset)
        result = await rf.review_decision(brain, "demo", d)
        assert result.status == "stale" and not result.appraisal and not result.sources


async def test_ignoring_an_available_compromise_cannot_discredit_the_priority(tmp_path, demo):
    async with session(demo, tmp_path / "ignored.db") as brain:
        decisions = []
        for n in (1, 2):
            d = await demo["choose"](brain, n, situation=demo["COMBINE"])
            await demo["confirm"](brain, d, n)
            await demo["outcome"](brain, d, n)
            reflection = await rf.review_decision(brain, "demo", d)
            assert reflection.missed == (("stay", "call"),) and not reflection.tensions
            decisions.append(d)
        result = await demo["later"](brain, tuple(decisions))
        assert result.status == "ok" and not result.reconsider
        assert result.recommended == ("stay",)
