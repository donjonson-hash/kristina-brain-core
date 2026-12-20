"""A self-description cannot be established by cherry-picking a relationship."""
import json
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import tendencies as t

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-tendencies.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "tendencies.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["teach"](brain)
        yield brain
    finally:
        await brain.shutdown()


def focus(view, value="honesty"):
    assert view.status == "ok"
    return next(item for item in view.tendencies if item.value == value)


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda c: c["id"])
def test_independent_diversity_panel(case):
    costs = {"a": "autonomy", "c": "closeness", "h": "care"}
    findings = {"-": "counter", "?": "pending"}
    days = tuple(t.Day(date(2026, 1, 1) + timedelta(days=n), partner, context,
                       findings.get(mark, "support"), costs.get(mark)) for n, partner, context, mark in case["days"])
    assert t.assess(days) == case["expected"]


async def test_observation_wish_and_counterexample_survive_independently(tmp_path, demo):
    story = await demo["replay"](tmp_path / "replay.db")
    rows = {row["id"]: next(v for v in row["tendencies"] if v["value"] == "honesty") for row in story}
    assert len([q for row in story for q in row["questions"]]) == 1
    assert rows["day15"]["signal"] == "candidate" and not rows["day15"]["responses"]
    assert [d["cost"] for d in rows["day15"]["days"]] == ["closeness", "autonomy", None, None]
    assert rows["restart"] == rows["keep"]
    assert rows["counter"]["signal"] == "challenged" and rows["counter"]["days"][-1]["partner"] == "guide"
    assert rows["expired"]["days"] == ()
    for key in ("keep", "restart", "counter", "expired"):
        assert rows[key]["responses"][0]["mode"] == "keep"
        assert rows[key]["responses"][0]["evidence"] == rows["day15"]["days"]
    assert [r["mode"] for r in rows["withdraw"]["responses"]] == ["keep", "withdraw"]
    assert rows["decline"]["signal"] == "candidate" and rows["decline"]["responses"][0]["mode"] == "decline"
    assert rows["one_person"]["signal"] == "local"
    assert rows["no_cost"]["signal"] == "cost_unproven"
    assert rows["unresolved"]["signal"] == "pending"


async def test_omitting_a_whole_group_or_changing_partner_is_detected(tmp_path, demo):
    async with session(demo, tmp_path / "scope.db") as brain:
        history = tuple([await demo["act"](brain, n) for n in range(1, 5)])
        first = await demo["read"](brain, history)
        assert focus(first).question
        assert await demo["read"](brain, history[::-1]) == first
        last = await demo["act"](brain, 5, avoid=True)
        assert (await demo["read"](brain, history)).status == "incomplete"
        assert not await first.is_current(brain, "demo", history=history)
        forged = last.model_copy(update={"partner_id": "marcel"})
        assert (await demo["read"](brain, history + (forged,))).status == "unverified"
        assert (await demo["read"](brain, history + history[-1:])).status == "unverified"
        assert not focus(await demo["read"](brain, history + (last,))).question
        assert not (await t.discover_tendencies(brain, "elsewhere", observer_id="writer",
                                               history=history + (last,))).tendencies


async def test_compromise_and_unexecuted_plans_are_not_costly_evidence(tmp_path, demo):
    async with session(demo, tmp_path / "free.db") as brain:
        history = [await demo["act"](brain, i, compromise=i == 1, execute=i != 3) for i in range(1, 5)]
        view = await demo["read"](brain, history)
        assert view.unexecuted == ("reply.choice3",)
        assert [d.scene for d in focus(view).days] == ["scene2", "scene4"]


async def test_same_day_counter_cannot_be_drowned_out_by_more_positive_examples(tmp_path, demo):
    async with session(demo, tmp_path / "flood.db") as brain:
        history = [await demo["act"](brain, n) for n in range(1, 5)]
        counter = (15, *demo["CASES"][4][1:])
        history.append(await demo["act"](brain, 5, case=counter, avoid=True))
        history.append(await demo["act"](brain, 6, case=demo["CASES"][3]))
        item = focus(await demo["read"](brain, history))
        assert item.signal == "challenged" and len(item.days) == 4 and item.days[-1].scene == "scene5"


async def test_discovery_has_no_preselected_value_and_does_not_edit_profile(tmp_path, demo):
    async with session(demo, tmp_path / "care.db") as brain:
        profile = await brain.profile_for("demo")
        goals = await brain.goals("demo")
        history = []
        for n, (day, partner, context, _, _, _) in enumerate(demo["CASES"][:4], 1):
            case = (day, partner, context, 2, (0, -1, 1, 0), "Я выбрала заботу.")
            history.append(await demo["act"](brain, n, case=case, avoid=True))
        # Caring at the expense of honesty alone could be one narrow priority.
        portrait = await demo["read"](brain, history)
        assert focus(portrait, "care").signal == "cost_unproven"
        assert focus(portrait).signal == "challenged"
        assert goals == await brain.goals("demo") and profile == await brain.profile_for("demo")


async def test_a_question_or_an_unrelated_delivery_cannot_become_an_intention(tmp_path, demo):
    async with session(demo, tmp_path / "voice.db") as brain:
        history = tuple([await demo["act"](brain, n) for n in range(1, 5)])
        view = await demo["read"](brain, history)
        for line in (focus(view).question, f"«{demo['KEEP']}»", "Я хочу и дальше выбирать заботу."):
            assert not view.delivery_cues("demo", text=line, delivery_id="keep")
        tags = view.delivery_cues("demo", text=demo["KEEP"], delivery_id="keep")
        assert tags and not focus(await demo["read"](brain, history)).responses
        await brain.ingest_message(scope_id="demo", event_id="aside", user_input="Подожди.")
        brain.clock.advance(minutes=17)
        await demo["send"](brain, "keep", demo["KEEP"], tags, 15 * 1440 + 60)
        assert (await demo["read"](brain, history)).status == "unverified"


async def test_reset_during_read_discards_pattern(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as brain:
        history = tuple([await demo["act"](brain, n) for n in range(1, 5)])
        read = t._read

        async def interrupt(*args, **kwargs):
            view = await read(*args, **kwargs)
            assert focus(view).question
            await brain.clear_expectations("demo")
            return view

        monkeypatch.setattr(t, "_read", interrupt)
        result = await demo["read"](brain, history)
        assert result.status == "stale" and not result.tendencies
