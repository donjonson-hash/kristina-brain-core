"""Evidence, personal language and future commitments have different lifetimes."""
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import ideals as mod

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-ideals.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "ideals.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["teach"](brain)
        tickets = (await demo["act"](brain, 1), await demo["act"](brain, 2, case=demo["SECOND"], avoid=True))
        yield brain, tickets, {}
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda row: row["id"])
def test_independent_opportunity_panel(case):
    a, b, joint = (0, 1, 0, -1), (0, -1, 0, 1), (0, 1, 0, 1)
    effects = dict(a=a, b=b, j=joint, p=(0, 1, 0, None), n=(0, 0, 0, 0), c=(-1, 1, 0, 1))
    events = []
    for k, (day, context, mark) in enumerate(case["events"]):
        when = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=day)
        plans = {"b": (b, a), "n": (joint, a, b)}.get(mark, (a, b))
        events.append(mod.Experience(when.date(), context, effects[mark], plans, (str(k),), k, when))
    for i, j in ((1, 3), (3, 1)):
        direction = mod.compare(tuple(events), i, j)
        assert direction.signal == case["expected"]
        assert bool(direction.question) == bool(direction.draft) == (case["expected"] == "possibility")


async def test_story_preserves_original_and_revised_words_even_after_withdrawal(tmp_path, demo):
    rows = {r["id"]: r for r in await demo["replay"](tmp_path / "story.db")}
    assert not rows["honesty"]["suggestions"]
    assert len(rows["possibility"]["suggestions"]) == 1
    for name in ("possibility", "promise", "boundary", "limit", "decline", "accept", "withdraw"):
        assert rows[name]["active"] is None
    assert rows["adopt"]["active"]["text"] == demo["ADOPT"]
    assert rows["adopt"]["active"]["suggestions"][0]["evidence"] == (
        ("reply.choice1", "act1", "result1"), ("reply.choice2", "act2", "result2"))
    assert rows["pending"]["directions"][4]["signal"] == "pending"
    assert rows["achieved"]["directions"][4]["signal"] == "achieved"
    assert rows["revise"]["active"]["text"] == demo["REVISE"]
    assert rows["restart"]["history"] == rows["revise"]["history"]
    assert [r["kind"] for r in rows["withdraw"]["history"]] == [
        "boundary", "limit", "promise", "adopt", "revise", "withdraw"]
    assert rows["withdraw"]["boundary"]["text"] == demo["BOUNDARY"]
    assert rows["withdraw"]["history"][2]["text"] == demo["PROMISE"]
    assert not rows["decline"]["suggestions"] and not rows["accept"]["suggestions"]
    for key in ("adopt", "decline", "accept"):
        assert all(not d["draft"] and not d["question"] for d in rows[key]["directions"])
    assert rows["reopen"]["suggestions"] == rows["possibility"]["suggestions"]
    assert rows["own"]["active"]["text"] == demo["OWN"] and not rows["own"]["active"]["suggestions"]


def test_boundary_and_conditional_actions_are_not_a_positive_ideal():
    assert mod.expression("Я не хочу быть таким человеком.") == "boundary"
    assert mod.expression("Я не обещаю вернуться в понедельник.") == "limit"
    assert mod.expression("Вот что я обещаю. Я позвоню вечером.") == "promise"
    assert mod.expression("Я зайду, если поезд придёт вовремя.") == "conditional"
    assert mod.expression("Если я закончу вовремя, я позвоню.") == "conditional"
    assert mod.expression("И если в среду ты вернёшься — я встречу тебя.") == "conditional"
    for line in ("«Мой идеал — жить у моря»", "Ты должна стать писательницей.",
                 "Я хочу стать сильнее?", "Я бы хотела стать художницей.",
                 "Мой идеал — стать певицей, сказала она.", "Я хочу стать учителем, если получится.",
                 "Я хочу стать собой. Я пока сомневаюсь.", "Я не исчезну без объяснений."):
        assert mod.expression(line) is None


async def test_exact_words_complete_history_and_no_automatic_goal(tmp_path, demo):
    async with session(demo, tmp_path / "words.db") as (brain, tickets, words):
        before, goals = await brain.profile_for("demo"), await brain.goals("demo")
        view = await demo["read"](brain, tickets, words)
        suggestion, = view.suggestions
        for text in (suggestion.question, suggestion.draft, demo["REVISE"], demo["WITHDRAW"]):
            assert not view.delivery_cues("demo", observer_id="writer", delivery_id="new", text=text)
        await demo["say"](brain, tickets, words, "start", demo["OWN"], 9000)
        current = await demo["read"](brain, tickets, words)
        assert current.active.text == demo["OWN"]
        assert not current.delivery_cues("demo", observer_id="writer", delivery_id="overwrite", text=demo["ADOPT"])
        assert (await demo["read"](brain, tickets, {})).status == "incomplete"
        assert (await demo["read"](brain, tickets, {"start": demo["ADOPT"]})).status == "unverified"
        assert (await demo["read"](brain, tickets[:1], words)).status == "incomplete"
        assert not await view.is_current(brain, "demo", observer_id="writer", decisions=tickets, writings=words)
        assert await brain.profile_for("demo") == before and await brain.goals("demo") == goals


async def test_late_observation_does_not_invent_the_past(tmp_path, demo):
    async with session(demo, tmp_path / "pending.db") as (brain, tickets, words):
        third = await demo["joint"](brain, 9000)
        tickets += (third,)
        await demo["say"](brain, tickets, words, "free", demo["OWN"], 9003)
        await demo["outcome"](brain, third, 9004)
        view = await demo["read"](brain, tickets, words)
        assert view.active.text == demo["OWN"] and not view.active.suggestions
        assert view.directions[4].signal == "achieved"


async def test_an_available_joint_plan_does_not_prove_it_was_tried(tmp_path, demo):
    async with session(demo, tmp_path / "alternative.db") as (brain, tickets, words):
        third = await demo["act"](brain, 3, case=(8, "marcel", "return", 3, (0, 1, 0, -1),
                                                   "Я ответила прямо."), compromise=True)
        view = await demo["read"](brain, tickets + (third,), words)
        assert view.directions[4].signal == "possibility" and not view.active


async def test_stale_and_wrong_scope_cannot_register_a_voice(tmp_path, demo):
    async with session(demo, tmp_path / "voice.db") as (brain, tickets, words):
        view = await demo["read"](brain, tickets, words)
        args = dict(observer_id="writer", delivery_id="new", text=demo["ADOPT"])
        assert not view.delivery_cues("other", **args)
        cues = view.delivery_cues("demo", **args)
        await brain.ingest_message(scope_id="demo", event_id="aside", user_input="Другой вопрос.")
        brain.clock.set_utc(demo["START"] + timedelta(minutes=9000))
        await demo["send"](brain, "new", demo["ADOPT"], cues, 9000)
        stale = await demo["read"](brain, tickets, {"new": demo["ADOPT"]})
        assert stale.status == "unverified" and not stale.active


async def test_reset_during_review_discards_draft(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as (brain, tickets, words):
        read = mod._read

        async def interrupt(*args, **kwargs):
            result = await read(*args, **kwargs)
            assert result.suggestions
            await brain.clear_expectations("demo")
            return result

        monkeypatch.setattr(mod, "_read", interrupt)
        view = await demo["read"](brain, tickets, words)
        assert view.status == "stale" and not view.suggestions
