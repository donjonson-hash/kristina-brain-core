"""Separate evidence about a habit from explicit consent to change it."""
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import change_choice as cc
from kristina_brain.value_conflicts import Part, Situation, _compare

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-change-choice.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "change_choice.py"))


@asynccontextmanager
async def session(demo, path, called=False):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["seed"](brain)
        history = tuple([await demo["act"](brain, n, called) for n in range(1, 4)])
        yield brain, history
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("row", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda row: row["id"])
def test_independent_outcome_panel(row):
    usual, other = (tuple(map(tuple, row[k])) for k in ("usual", "other"))
    base, trial = tuple(row["base"]), tuple(row["trial"])
    parts = (Part("base", base), Part("trial", trial))
    for order in (parts, parts[::-1]):
        choice = _compare(Situation(order, 1), (("autonomy", "closeness"),))
        winner = choice.recommended[0] if choice.recommended else None
        assert cc._assess(usual, other, base, trial, winner).action == row["expected"]


async def test_scoped_refusal_survives_sleep_and_reopening_does_not_create_a_wish(tmp_path, demo):
    story = {r["id"]: r for r in await demo["replay"](tmp_path / "story.db")}
    rows = {name: r["result"] for name, r in story.items()}
    for key, reason in dict(day1="unstable", day2="unstable", busy="unavailable", closed="closed",
                            restart="closed", counterexample="counterexample", wish="explicit_wish",
                            withdrawn="withdrawn", partial="unknown").items():
        assert rows[key]["assessment"]["reason"] == reason
        assert rows[key]["plan"] is rows[key]["draft"] is None
    for key in ("day3", "open"):
        assert rows[key]["assessment"]["values"] == ("closeness",)
        assert rows[key]["plan"] == ("stay", "call")
        assert rows[key]["assessment"]["action"] == "try_change"
        assert story[key]["model"]["desired"] is None
        assert story[key]["model"]["comparison"]["gap"] is False
    assert rows["restart"]["boundary_source"] == "reply.stop"
    assert rows["open"]["boundary_source"] == "reply.reopen"
    assert rows["counterexample"]["evidence"][-1]["sources"][-1] == "outcome4"
    assert rows["keep"]["assessment"]["action"] == "keep"
    assert story["keep"]["model"]["comparison"]["gap"] is True


async def test_opposite_direction_and_actual_choice_are_independent(tmp_path, demo):
    async with session(demo, tmp_path / "reverse.db", called=True) as (brain, history):
        # A call now strains the relationship. Staying without calling is a real alternative.
        scene = Situation((Part("stay", (1, 1, 1, 1)), Part("fly", (-1, 0, 0, 1)),
                           Part("call", (0, 0, 0, -1), attach_to=("stay",))), 2)
        args = dict(**demo["REQUEST"], history=history, scene_id="next", situation=scene)
        before = await brain.goals("demo")
        result = await cc.preview_change(brain, "demo", **args)
        assert result.plan == ("stay",) and result.assessment.action == "try_change"
        assert await result.is_current(brain, "demo", **args)
        assert not await result.is_current(brain, "demo", **(args | dict(scene_id="different")))
        assert await brain.goals("demo") == before
        await demo["boundary"](brain, demo["CLOSE"], "pause", 4400)
        assert not await result.is_current(brain, "demo", **args)
        assert (await cc.preview_change(brain, "demo", **args)).assessment.reason == "closed"


async def test_no_cherry_picking_replaying_or_ignoring_priorities(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "choice.db") as (brain, history):
        view = demo["inspect_scene"]
        assert (await view(brain, history[1:])).assessment.reason == "incomplete"
        assert (await view(brain, history, scene="visit2")).assessment.reason == "reused_scene"
        scene = demo["COMBINE"]
        equal = Part("call", (0, 0, 0, 0), attach_to=("stay",))
        tied = replace(scene, parts=(*scene.parts[:2], equal))
        assert (await view(brain, history, tied)).assessment.reason == "no_clear_improvement"
        original = cc.preview_value_conflict

        async def changed(*args, **kwargs):
            result = await original(*args, **kwargs)
            return replace(result, basis=tuple(b for b in result.basis if not b.lower))

        monkeypatch.setattr(cc, "preview_value_conflict", changed)
        assert (await view(brain, history)).assessment.reason == "basis_changed"


async def test_boundary_is_scoped_and_cannot_be_opened_by_a_quote(tmp_path, demo):
    async with session(demo, tmp_path / "stop.db") as (brain, history):
        for text in (f"«{demo['OPEN']}»", demo["OPEN"][:-1] + "?", "Может быть, " + demo["OPEN"]):
            assert not cc.boundary_cues("demo", **demo["REQUEST"], delivery_id="quote", text=text)
        await demo["boundary"](brain, demo["CLOSE"], "stop", 4400)
        other = await cc.preview_change(brain, "demo", **(demo["REQUEST"] | dict(partner_id="other")),
                                        history=(), scene_id="fresh", situation=demo["COMBINE"])
        assert not other.boundary_source and other.assessment.reason == "unstable"
        await demo["boundary"](brain, demo["OPEN"], "late", 4390)
        assert (await demo["inspect_scene"](brain, history)).assessment.reason == "unverified"


async def test_race_drops_candidate_on_new_message(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as (brain, history):
        evaluate = cc._evaluate

        async def interrupt(*args, **kwargs):
            result = await evaluate(*args, **kwargs)
            assert result.plan
            await demo["boundary"](brain, demo["CLOSE"], "pause", 4400)
            return result

        monkeypatch.setattr(cc, "_evaluate", interrupt)
        result = await demo["inspect_scene"](brain, history)
        assert result.assessment.reason == "stale" and not result.draft and not result.plan
