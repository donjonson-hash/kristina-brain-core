"""Cross-module contracts of the isolated 0.1 world."""

import asyncio
import socket
import sqlite3
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore, mock
from kristina_brain.clock import FixedClock


def encounter(uid, samples=None):
    return {"id": uid, "type": "encounter", "samples": samples or ["center"] * 4}


async def priors(core):
    for action in ("nod", "look-left"):
        await core.process({"id": "prior-" + action, "type": "example", "action": action, "effect": "seen"})


def feedback(uid, command_id, effect):
    return {"id": uid, "type": "feedback", "command_id": command_id, "effect": effect}


@pytest.mark.parametrize(
    ("outcome", "probability", "next_motion"),
    [("seen", 0.75, "nod"), ("not_seen", 0.5, "look-left"), ("unknown", 2 / 3, "nod")],
)
async def test_outcome_not_execution_drives_next_choice(tmp_path, monkeypatch, outcome, probability, next_motion):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network call")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    path = tmp_path / "world.db"
    async with AutonomousCore(path) as core:
        await priors(core)
        original = await core.status()
        trial = await core.process(encounter("one"))
        assert trial["action"] == "nod" and trial["prediction"] == 2 / 3
        source = await core.memory(trial["source_id"])
        assert source["source"]["author_id"] == "mock-detector" and source["interpretations"]
        assert source["original"] == {"samples": ["center"] * 3}
        cid = trial["receipt"]["command_id"]
        before = await core.status()
        assert before["beliefs"] == original["beliefs"] and before["awaiting"]["command_id"] == cid
    async with AutonomousCore(path) as core:
        assert await core.memory(trial["source_id"]) == source
        assert "receipt" not in await core.process(encounter("one"))
        with pytest.raises(ValueError, match="matching"):
            await core.process(feedback("bad", "c-" + "0" * 32, "seen"))
        with pytest.raises(ValueError, match="pending"):
            await core.process(encounter("two"))
        assert await core.status() == before
        response = feedback("answer", cid, outcome)
        result = await core.process(response)
        assert result["belief"]["probability"] == probability
        assert (result["status"] == "fulfilled") == (outcome == "seen")
        assert (await core.process(response))["duplicate"]
        with pytest.raises(ValueError, match="different"):
            await core.process({**response, "effect": "unknown" if outcome == "seen" else "seen"})
    async with AutonomousCore(path) as core:
        state = await core.status()
        assert state["awaiting"] is None
        assert state["beliefs"]["gaze-effect"] == original["beliefs"]["gaze-effect"]
        if outcome == "unknown":
            assert state["beliefs"] == original["beliefs"]
        next_trial = await core.process(encounter("two"))
        assert next_trial["action"] == next_motion
        assert next_trial["receipt"]["command_id"] != cid
        with pytest.raises(ValueError, match="matching"):
            await core.process(feedback("stale", cid, "seen"))
        confirmed = await core.process(feedback("confirmed", next_trial["receipt"]["command_id"], "seen"))
        assert confirmed["status"] == "fulfilled"
        assert (await core.status())["awaiting"] is None


async def test_no_borrowed_presence_or_default_history(tmp_path):
    async with AutonomousCore(tmp_path / "world.db") as core:
        assert (await core.process(encounter("cold")))["reason"] == "no_supported_gain"
        await priors(core)
        for index, samples in enumerate(
            (
                ["left", "center", "left", "left"],
                ["ambiguous"] * 4,
                ["center"] * 3 + ["absent"],
                ["left"] * 3 + ["right"],
            )
        ):
            row = await core.process(encounter(str(index), samples))
            assert row["status"] == "hold" and "receipt" not in row
            assert (await core.status())["awaiting"] is None
            assert not (await core._brain.scene_memory(core._scope))["facts"]
        with pytest.raises(ValueError):
            await core.process({**encounter("fake"), "action": "nod"})
        assert (await core.process(encounter("fresh")))["status"] == "observing"


async def test_rollback_after_claim_and_concurrent_retry(tmp_path, monkeypatch):
    path = tmp_path / "world.db"
    async with AutonomousCore(path) as core:
        await priors(core)
        before = await core.status()
        with monkeypatch.context() as m:
            m.setattr(
                mock,
                "render",
                lambda claim: {"command_id": claim["command"]["command_id"], "status": "completed", "started": True},
            )
            with pytest.raises(RuntimeError, match="receipt"):
                await core.process(encounter("retry"))
        assert await core.status() == before
    async with AutonomousCore(path) as first, AutonomousCore(path) as second:
        pair = await asyncio.gather(first.process(encounter("retry")), second.process(encounter("retry")))
        assert sum("receipt" in r for r in pair) == 1
        assert sum(r["duplicate"] for r in pair) == 1
        state = await first.status()
        assert state["events"] == before["events"] + 1
        assert state == await second.status()
        assert state["awaiting"]["executed"]


async def test_night_tick_and_awaiting_feedback_are_independent(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 23, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "night.db", clock=clock) as core:
        await priors(core)
        trial = await core.process(encounter("night"))
        tick = await core.process({"type": "tick", "id": "sleep"})
        assert tick["sleep"] and not tick["sent"]
        assert not (await core.process({"type": "tick", "id": "rest"}))["sleep"]
        assert (await core.status())["awaiting"]["command_id"] == trial["receipt"]["command_id"]


async def test_refuse_unrelated_database(tmp_path):
    path = tmp_path / "other.db"
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE other(x)")
        mode = db.execute("PRAGMA journal_mode").fetchone()
        with pytest.raises(ValueError, match="dedicated"):
            async with AutonomousCore(path):
                pytest.fail("accepted unrelated database")
        assert db.execute("PRAGMA journal_mode").fetchone() == mode
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == [("other",)]
    finally:
        db.close()


async def test_cold_start_after_failed_example(tmp_path):
    async with AutonomousCore(tmp_path / "world.db") as core:
        sample = {"id": "bad", "type": "example", "action": "nod", "effect": "not_seen"}
        await core.process(sample)
        assert (await core.process(encounter("before")))["status"] == "hold"
        await core.process({**sample, "id": "good", "effect": "seen"})
        with pytest.raises(ValueError, match="overwrite"):
            await core.process({**sample, "id": "rewrite"})
        row = await core.process(encounter("after"))
        assert row["action"] == "nod" and row["prediction"] == 0.5
