"""Separate repeated tension, a delivered response and actual subsequent action."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import priority_revision as pr
from kristina_brain.value_conflicts import Part, Situation, _compare

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-priority-revision.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "priority_revision.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["establish"](brain)
        yield brain
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda c: c["id"])
def test_independent_ranking_panel_with_permuted_actions(case):
    parts = tuple(Part(k, tuple(v)) for k, v in case["plans"].items())
    edges = tuple(map(tuple, case["edges"]))
    for order in (parts, parts[::-1]):
        scene = Situation(order, 1)
        base = _compare(scene, edges)
        after = _compare(scene, pr._order(edges, edges[0], "reverse"))
        assert [p[0] for p in base.possible] == case["before"]
        assert [p[0] for p in after.possible] == case["after"]
        if not case["after"]:
            assert after.status == "inconsistent" and not after.recommended


async def test_replay_before_after_isolation_third_act_and_revocation(tmp_path, demo):
    r = {row["id"]: row for row in await demo["replay"](tmp_path / "history.db")}
    assert all(row["status"] == "ok" for row in r.values())
    assert not r["visit1"]["question"] and r["visit2"]["question"]
    assert r["visit2"]["reversed_options"] == (("truth",),)
    for case in ("before", "visit1", "visit2", "other_person", "other_context", "keep", "withdraw"):
        assert r[case]["recommended"] == ("promise",)
    for case in ("no_conflict", "together"):
        assert r[case]["recommended"] == ("together",) and not r[case]["question"]
    for case in ("reverse", "after_third", "restart"):
        assert r[case]["recommended"] == ("truth",)
        assert r[case]["priority_sources"] == ("line10", "line9")
        assert r[case]["conflicts"] == r["visit2"]["conflicts"]
        assert r[case]["original"] == (("closeness", "honesty"),)
    assert r["after_third"]["third"]["plan"] == ("truth",)
    assert r["after_third"]["third"]["observed"] == (0, 1, 0, 0)
    assert len(r["withdraw"]["statements"]) == 2 and not r["withdraw"]["question"]
    assert r["release"]["possible"] == (("promise",), ("truth",)) and r["release"]["recommended"] is None
    assert r["keep"]["statements"][0]["mode"] == "keep" and not r["keep"]["question"]


@pytest.mark.parametrize("kwargs", [
    {"day": 1}, {"executed": False}, {"result": None}, {"result": (0, -1, None, 1)},
    {"result": (0, -1, -1, 1)}, {"result": (0, -1, 0, 0)}, {"plan": ("truth",)},
])
async def test_one_valid_day_never_suffices(tmp_path, demo, kwargs):
    async with session(demo, tmp_path / "one.db") as brain:
        history = (await demo["act"](brain, 1), await demo["act"](brain, 2, **kwargs))
        view = await demo["read"](brain, history)
        assert view.status == "ok" and not view.question
        assert not view.delivery_cues("demo", text=demo["REVERSE"], delivery_id="early")


async def test_complete_scoped_history_and_no_forged_or_replayed_decision(tmp_path, demo):
    async with session(demo, tmp_path / "audit.db") as brain:
        history = tuple([await demo["act"](brain, i) for i in (1, 2)])
        view = await demo["read"](brain, history[::-1])
        assert view.question
        forged = history[0].model_copy(update={"decisive": ()})
        assert (await demo["read"](brain, (forged, history[1]))).status == "unverified"
        assert (await demo["read"](brain, history, scene="visit1")).status == "unverified"
        assert (await demo["read"](brain, history, partner_id="other")).status == "unverified"
        third = await demo["act"](brain, 3, result=None)
        assert (await demo["read"](brain, history)).status == "incomplete"
        assert not (await demo["read"](brain, history + (third,))).question


async def test_silence_quote_and_stale_delivery_cannot_change_ranking(tmp_path, demo):
    async with session(demo, tmp_path / "voice.db") as brain:
        history = tuple([await demo["act"](brain, i) for i in (1, 2)])
        goals = await brain.goals("demo")
        view = await demo["read"](brain, history)
        for text in ("", view.question, f"«{demo['REVERSE']}»", demo["REVERSE"][:-1] + "?"):
            assert not view.delivery_cues("demo", text=text, delivery_id="reply")
        cues = view.delivery_cues("demo", text=demo["REVERSE"], delivery_id="reply")
        assert cues and await demo["read"](brain, history) == view
        assert await brain.goals("demo") == goals
        await brain.ingest_message(scope_id="demo", event_id="interrupt", user_input="Погоди.")
        assert not await view.is_current(brain, "demo", **demo["PAIR"], history=history,
                                         scene_id="next", situation=demo["DILEMMA"])
        brain.clock.advance(minutes=7)
        await demo["send"](brain, "reply", demo["REVERSE"], cues, 2910)
        stale = await demo["read"](brain, history)
        assert stale.status == "unverified" and stale.recommended is None


async def test_new_priority_evidence_does_not_inherit_a_previous_revision(tmp_path, demo):
    async with session(demo, tmp_path / "drift.db") as brain:
        history = tuple([await demo["act"](brain, i) for i in (1, 2)])
        await demo["say"](brain, history, demo["REVERSE"], "turn", 2910)
        brain.clock.advance(minutes=1)
        rule = demo["priority_claim"]("closeness", "honesty")
        await demo["deliver"](brain, 2911, f"Я обняла сестру. Я поняла, что {rule}.")
        result = await demo["read"](brain, history)
        assert result.status == "basis_changed" and not result.recommended


async def test_age_limit_before_adoption_and_concurrent_change(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as brain:
        history = tuple([await demo["act"](brain, i) for i in (1, 2)])
        original = pr._read

        async def interrupt(*args, **kwargs):
            view = await original(*args, **kwargs)
            assert view.question
            await brain.ingest_message(scope_id="demo", event_id="interrupt", user_input="Стоп.")
            return view

        with monkeypatch.context() as patch:
            patch.setattr(pr, "_read", interrupt)
            stale = await demo["read"](brain, history)
            assert stale.status == "stale" and not stale.question and not stale.recommended
        brain.clock.advance(hours=31 * 24)
        old = await demo["read"](brain, history)
        assert old.status == "ok" and not old.question
