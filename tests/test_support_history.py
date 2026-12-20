"""Temporal isolation, forecast provenance and revocation across real SQLite replays."""
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain import support_history as history

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return run_path(str(EXAMPLES / "support_history.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["seed"](brain, 9)
        yield brain
    finally:
        await brain.shutdown()


async def read(brain, demo, **kwargs):
    return await history.preview_support_history(
        brain, "demo", **(demo["PAIR"] | dict(condition_id="ordinary") | kwargs),
    )


async def test_live_requests_beat_habits_then_habits_can_change(tmp_path, demo):
    rows = await demo["replay"](tmp_path / "restart.db")
    assert rows[0]["ordinary"]["sources"] == [("observed.choice25", "reply.clarify", "answer")]
    assert [row["ordinary"]["recurring"] for row in rows] == [
        None, None, None, None, "together", "together", "together", None, "listen", None,
    ]
    assert [row["urgent"]["recurring"] for row in rows] == [None] * 5 + ["space"] * 4 + [None]
    assert rows[6]["step"] == rows[6]["ordinary"]["current"] == "listen"
    assert rows[6]["urgent"]["current"] is None
    assert rows[-1]["step"] == "stop" and rows[-1]["ordinary"]["reset"] == ("partner9",)


@pytest.mark.parametrize("mode", ["day", "scene"])
async def test_one_evening_or_one_scene_cannot_create_a_pattern(mode, tmp_path, demo):
    async with session(demo, tmp_path / "burst.db") as brain:
        for i in range(1, 11):
            await demo["direct"](brain, i, demo["DISCUSS"], **({"day": 1} if mode == "day" else {"scene": "one"}))
        view = await read(brain, demo)
        assert view.recurring is None and len(view.evidence) == 1
        assert view.evidence[0].sources == ("partner10",)


async def test_clock_scope_and_identity_invalidate_previous_view(tmp_path, demo):
    async with session(demo, tmp_path / "age.db") as brain:
        for i in range(1, 4):
            await demo["direct"](brain, i, demo["SPACE"])
        args = demo["PAIR"] | dict(condition_id="ordinary")
        before = await brain.store.get_expectation_state("demo")
        view = await read(brain, demo)
        assert view.recurring == view.current == "space" and await view.is_current(brain, "demo", **args)
        for key in ("observer_id", "context_id", "partner_id", "condition_id"):
            assert not (await read(brain, demo, **{key: "other"})).evidence
        assert not await view.is_current(brain, "another", **args)
        brain.clock.advance(hours=1)
        assert not await view.is_current(brain, "demo", **args)
        aged = await read(brain, demo)
        assert aged.current is None and aged.recurring == "space"
        brain.clock.advance(hours=24 * 30)
        assert not (await read(brain, demo)).evidence
        assert before == await brain.store.get_expectation_state("demo")


async def test_unknown_reply_is_not_consent_and_correction_retires_prior(tmp_path, demo):
    async with session(demo, tmp_path / "correction.db") as brain:
        for i in range(1, 4):
            await demo["direct"](brain, i, demo["LISTEN"])
        assert await demo["direct"](brain, 4, "Пока сам не знаю.") == "hold"
        view = await read(brain, demo)
        assert view.current == "unclear" and view.recurring == "listen" and len(view.evidence) == 3
        await demo["direct"](brain, 5, "Ты меня неправильно поняла.")
        await demo["direct"](brain, 6, demo["SPACE"])
        after = await read(brain, demo)
        assert after.recurring is None and after.reset_sources == ("partner5",)
        assert len(after.evidence) == 1


async def test_withdrawing_a_clarification_answer_removes_its_support(tmp_path, demo):
    async with session(demo, tmp_path / "revoke.db") as brain:
        brain.clock.advance(hours=1)
        await demo["ask"](brain, await demo["trigger"](brain))
        assert not (await read(brain, demo)).evidence
        result = await demo["answer"](brain, demo["SPACE"])
        for i in range(1, 3):
            await demo["direct"](brain, i, demo["SPACE"])
        view = await read(brain, demo)
        assert view.recurring == "space"
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id="answer", source_revision=result.turn, interpretation_id="withdraw",
            zone="semantic", meaning_id=None, expected_version=1,
        ))
        after = await read(brain, demo)
        assert after.status == "unverified" and not after.evidence and not after.recurring


async def test_incomplete_and_reset_during_read_never_surface_an_old_pattern(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "state.db") as brain:
        await demo["direct"](brain, 1, demo["LISTEN"])
        with monkeypatch.context() as patch:
            patch.setattr(history, "_LIMIT", 1)
            assert (await read(brain, demo)).status == "incomplete"
        collect = history._collect

        async def reset(*args, **kwargs):
            events = await collect(*args, **kwargs)
            await brain.clear_expectations("demo")
            return events

        monkeypatch.setattr(history, "_collect", reset)
        view = await read(brain, demo)
        assert view.status == "stale" and not view.evidence and view.current is None
