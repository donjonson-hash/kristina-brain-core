"""A question about an experience is not the character's new belief."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import qualification as q
from kristina_brain.change_choice import boundary_cues

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-qualification.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "qualification.py"))


@asynccontextmanager
async def session(demo, path, *, establish=True):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["establish" if establish else "seed"](brain)
        yield brain
    finally:
        await brain.shutdown()


async def experience(demo, brain):
    return tuple([await demo["day"](brain, i, i % 2 == 1, demo["MIXED" if i % 2 else "GOOD"]) for i in range(1, 5)])


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda case: case["id"])
def test_independent_panel(case):
    effects = {"-": (1, 1, 0, -1), "+": (1, 1, 0, 1), "0": (1, 1, 0, 0),
               "!": (1, -1, 0, 1), "?": (1, 1, 0, None)}
    days = tuple((key.startswith("call"), effects[key[-1]]) for key in case["days"])
    assert q.contrast(days) == case["expected"]
    assert q.contrast(days[::-1]) == case["expected"]


async def test_exception_keeps_old_and_new_sources_beyond_window(tmp_path, demo):
    rows = {r["id"]: r for r in await demo["replay"](tmp_path / "story.db")}
    question = rows["day4"]
    original = rows["origin"]["local_rule"]
    assert question["question"] and question["position"] == "original"
    assert rows["mixed"]["signal"] == "mixed" and rows["support"]["signal"] == "support"
    assert rows["retained"]["position"] == "retained"
    for case in ("another_person", "another_context", "retained", "withdrawn", "day4"):
        assert rows[case]["local_rule"] == original
    for case in ("qualified", "restart"):
        row = rows[case]
        assert row["local_rule"] == demo["QUALIFY"] and not row["question"]
        assert row["grounds"] == (("line11", "line11"), ("line12", "line12"))
        assert row["steps"][0]["evidence"] == question["evidence"]
        assert [e["sources"][-1] for e in row["steps"][0]["evidence"]] == [f"result{i}" for i in range(1, 5)]
    assert rows["restart"]["steps"] == rows["qualified"]["steps"]
    assert [s["source"] for s in rows["withdrawn"]["steps"]] == ["reply.exception", "reply.withdraw"]


async def test_valuing_communication_does_not_imply_a_rule_about_calling(tmp_path, demo):
    async with session(demo, tmp_path / "no.db", establish=False) as brain:
        history = await experience(demo, brain)
        view = await demo["read"](brain, history)
        assert view.status == "no_basis" and view.local_rule is None
        for n, sentence in enumerate(("Я позвонила брату.", "Я набрала номер сестры."), 6000):
            brain.clock.set_utc(demo["START"] + demo["timedelta"](minutes=n))
            await demo["deliver"](brain, n, sentence + " Я поняла, что " + q.RULE + ".")
        late = await demo["read"](brain, history)
        assert late.signal == "insufficient" and not late.evidence


async def test_incomplete_same_day_and_unexecuted_are_not_independent_losses(tmp_path, demo):
    async with session(demo, tmp_path / "partial.db") as brain:
        history = list(await experience(demo, brain))
        assert (await demo["read"](brain, history[1:])).status == "incomplete"
        history.append(await demo["day"](brain, 5, False, None, day_id=4))
        history.append(await demo["day"](brain, 6, False, demo["GOOD"], executed=False))
        view = await demo["read"](brain, history)
        assert view.signal == "unknown" and not view.question
        assert [e.scene for e in view.evidence] == ["day1", "day2", "day3", "day5"]


async def test_adoption_requires_own_delivery_on_the_expected_turn(tmp_path, demo):
    async with session(demo, tmp_path / "stale.db") as brain:
        history = await experience(demo, brain)
        goals = await brain.goals("demo")
        view = await demo["read"](brain, history)
        assert view.question
        for text in (view.question, f"«{demo['QUALIFY']}»", demo["QUALIFY"][:-1] + "?"):
            assert not view.delivery_cues("demo", text=text, delivery_id="accept")
        cues = view.delivery_cues("demo", text=demo["QUALIFY"], delivery_id="accept")
        assert cues and await brain.goals("demo") == goals
        assert (await demo["read"](brain, history)).position == "original"
        await brain.ingest_message(scope_id="demo", event_id="aside", user_input="Продолжаем.")
        assert not await view.is_current(brain, "demo", **demo["REQUEST"], history=history)
        brain.clock.advance(minutes=10)
        await demo["send"](brain, "accept", demo["QUALIFY"], cues, 5810)
        result = await demo["read"](brain, history)
        assert result.status == "unverified" and not result.local_rule


async def test_withdrawing_general_rule_cannot_leave_an_orphaned_exception(tmp_path, demo):
    async with session(demo, tmp_path / "rule.db") as brain:
        history = await experience(demo, brain)
        await demo["say"](brain, history, demo["QUALIFY"], "exception", 5810)
        view = await demo["read"](brain, history)
        assert view.position == "qualified"
        brain.clock.advance(minutes=1)
        await demo["deliver"](brain, 5811, "Я отказываюсь от убеждения, что " + q.RULE + ".")
        assert not await view.is_current(brain, "demo", **demo["REQUEST"], history=history)
        assert (await demo["read"](brain, history)).status == "no_basis"


async def test_boundary_during_read_vetoes_new_question(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "boundary.db") as brain:
        history = await experience(demo, brain)
        text = "Я не хочу обсуждать, стоит ли звонить первой, когда он просит дать ему время."
        cues = boundary_cues("demo", **demo["REQUEST"], delivery_id="pause", text=text)
        read = q._read

        async def interrupt(*args, **kwargs):
            result = await read(*args, **kwargs)
            assert result.question
            brain.clock.advance(minutes=10)
            await demo["send"](brain, "pause", text, cues, 5810)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(q, "_read", interrupt)
            stale = await demo["read"](brain, history)
            assert stale.status == "stale" and not stale.question
        closed = await demo["read"](brain, history)
        assert closed.status == "closed" and not closed.question
