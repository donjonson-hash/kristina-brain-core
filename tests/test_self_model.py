"""Evidence and falsification controls for the situated self-model."""
import json
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain import self_model as sm
from kristina_brain.value_conflicts import Part

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-self-model.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "self_model.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["seed"](brain)
        yield brain
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("row", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda row: row["id"])
def test_independent_cases_and_reversal(row):
    acts = tuple(row["acts"])
    observed = sm.compare(row["said"], row["desired"], acts)
    assert asdict(observed) == {k: row[k] for k in ("pattern", "gap", "goal")}
    reverse = sm.compare(*(None if v is None else not v for v in (row["said"], row["desired"])),
                         tuple(None if v is None else not v for v in acts))
    assert (observed.goal, observed.gap) == (reverse.goal, reverse.gap)


async def test_acting_differently_cannot_rewrite_a_statement(tmp_path, demo):
    rows = {row["id"]: row for row in await demo["replay"](tmp_path / "demo.db")}
    assert rows["visit1"]["excluded"] == ("act1",)
    assert rows["visit4"]["comparison"] == dict(pattern="rarely", gap=True, goal=False)
    assert not rows["correction"]["comparison"]["gap"]
    assert rows["wish"]["draft"] and not rows["wish"]["progress"]
    assert rows["restart"]["evidence"] == rows["wish"]["evidence"]
    assert rows["restart"]["busy"]["status"] == "unavailable"
    assert rows["restart"]["available"]["plan"] == ("stay", "call")
    assert rows["visit5"]["progress"] == (True,)
    assert rows["visit6"]["comparison"]["pattern"] == "varies"
    assert rows["visit7"]["comparison"] == dict(pattern="usually", gap=True, goal=False)
    assert rows["visit7"]["progress"] == (True, True, True)
    assert rows["visit7"]["said"] == rows["correction"]["said"]
    assert rows["updated"]["comparison"]["gap"] is False


async def test_no_opportunity_one_scene_or_one_day_is_not_a_habit(tmp_path, demo):
    async with session(demo, tmp_path / "one.db") as brain:
        await demo["say"](brain, demo["WISH"], "wish", 20)
        history = [await demo["act"](brain, i, False, day=1) for i in range(1, 5)]
        history.extend([await demo["act"](brain, i, True, scene="same") for i in (5, 6, 7)])
        history.append(await demo["act"](brain, 8, None))
        history.append(await demo["act"](brain, 9, False, executed=False))
        result = await demo["read"](brain, history)
        assert [x.execution for x in result.evidence] == ["act4", "act7"]
        assert result.excluded == ("act8",) and result.unexecuted == ("reply.plan9",)
        assert result.comparison.pattern == "insufficient" and result.draft is None
        assert result.progress == (False, True)


async def test_loss_of_closeness_does_not_mean_no_call(tmp_path, demo):
    async with session(demo, tmp_path / "outcomes.db") as brain:
        calls = [await demo["act"](brain, i, True, result=None if i == 2 else demo["MIXED"]) for i in (1, 2, 3)]
        state = await brain.store.get_expectation_state("demo")
        before = await brain.goals("demo")
        result = await demo["read"](brain, calls)
        assert result.comparison.pattern == "usually" and not result.desired and not result.said
        assert result.draft is None and result.comparison.gap is None
        assert state == await brain.store.get_expectation_state("demo")
        assert before == await brain.goals("demo")
        brain.clock.advance(hours=31 * 24)
        assert not await result.is_current(brain, "demo", **demo["REQUEST"], history=tuple(calls))
        assert not (await demo["read"](brain, calls)).evidence


async def test_receipts_cannot_be_omitted_duplicated_or_relabelled(tmp_path, demo):
    async with session(demo, tmp_path / "scope.db") as brain:
        history = tuple([await demo["act"](brain, i, i == 4) for i in range(1, 5)])
        assert (await demo["read"](brain, history[:-1])).status == "incomplete"
        assert (await demo["read"](brain, history + history[-1:])).status == "unverified"
        assert await demo["read"](brain, history[::-1]) == await demo["read"](brain, history)
        for change in (dict(partner_id="other"), dict(observer_id="other"), dict(context_id="elsewhere"),
                       dict(practice=replace(demo["CALL"], condition="когда мы в ссоре"))):
            result = await sm.preview_self_model(brain, "demo", **(demo["REQUEST"] | change), history=history)
            assert not result.evidence and not result.draft
        assert not (await sm.preview_self_model(brain, "other", **demo["REQUEST"], history=history)).evidence
        forged = history[-1].model_copy(update=dict(plan=demo["CALL"].skipping))
        assert (await demo["read"](brain, (*history[:-1], forged))).status == "unverified"


async def test_independent_withdrawal_and_incompatible_next_scene(tmp_path, demo):
    async with session(demo, tmp_path / "withdraw.db") as brain:
        await demo["say"](brain, demo["SAID"], "before", 14)
        history = tuple([await demo["act"](brain, i, False) for i in range(1, 4)])
        await demo["say"](brain, demo["WISH"], "wish", 4500)
        view = await demo["read"](brain, history)
        assert view.draft and not view.progress
        option = demo["COMBINE"]
        harmful = Part("call", (-1, -1, 0, 0), attach_to=("stay",))
        denied = await sm.preview_opportunity(
            brain, "demo", **demo["REQUEST"], history=history, scene_id="fresh",
            situation=replace(option, parts=(*option.parts[:2], harmful)),
        )
        assert denied.status == "conflict" and not denied.plan
        await demo["say"](brain, demo["DROP"], "drop", 4501)
        result = await demo["read"](brain, history)
        assert result.desired.value is None and result.said == view.said and not result.draft
        assert not await view.is_current(brain, "demo", **demo["REQUEST"], history=history)


async def test_backdated_choice_cannot_show_progress(tmp_path, demo):
    async with session(demo, tmp_path / "dates.db") as brain:
        await demo["say"](brain, demo["WISH"], "wish", 2000)
        choice = await demo["act"](brain, 1, True)
        brain.clock.advance(hours=24)
        result = await demo["read"](brain, (choice,))
        assert result.status == "unverified" and not result.progress


async def test_ambiguous_text_and_revoked_evidence_are_not_claims(tmp_path, demo):
    async with session(demo, tmp_path / "claims.db") as brain:
        for text in ("Она обычно звонит первой, когда мы в разных городах.",
                     "«Я обычно звоню первой, когда мы в разных городах.»",
                     "Я обычно звоню первой, когда мы в разных городах?",
                     "Я бы хотела научиться звонить первой, когда мы в разных городах."):
            assert not sm.statement_cues("demo", **demo["REQUEST"], delivery_id="test", text=text)
        await demo["say"](brain, demo["WISH"], "wish", 15)
        source = (await brain.store.get_memory_entry("demo", "reply.wish"))["source"]
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id=source["source_id"], source_revision=source["revision"], zone="associative",
            interpretation_id="cancel", meaning_id=None, expected_version=1,
        ))
        result = await demo["read"](brain, ())
        assert result.status == "unverified" and not result.desired


async def test_reset_during_lookup_discards_portrait(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "reset.db") as brain:
        await demo["say"](brain, demo["WISH"], "wish", 16)
        lookup = sm._read

        async def reset(*args, **kwargs):
            result = await lookup(*args, **kwargs)
            await brain.clear_expectations("demo")
            return result

        monkeypatch.setattr(sm, "_read", reset)
        result = await demo["read"](brain, ())
        assert result.status == "stale" and not result.desired
