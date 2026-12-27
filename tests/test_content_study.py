"""An outcome belongs to one paid encounter and can affect only a later decision."""
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment27 import condition, prepare
from kristina_brain.autonomous.experiment28 import FRESH, LETTER, experiment, library
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


def actions(trace):
    return [r for r in trace if r["choice"].get("debited")]


async def test_prior_readings_change_the_decision_with_mood_and_reserve_fixed():
    cases = {r["case"]: r for r in await experiment()}
    actual, control = cases["disappointment"], cases["without_readings"]
    assert all(row["first"][0] == actual["first"][0] for row in cases.values())
    assert actual["first"] == control["first"]
    book, letter = actions(actual["first"])
    assert book["choice"]["selected"] == "book" and letter["choice"]["selected"] == "letter"
    assert book["content"]["actual"] < 0 < book["content"]["expected"]
    assert letter["content"]["actual"] > letter["content"]["expected"] > 0
    for tick in (book, letter):
        outcome = tick["content"]
        gain = next(o["gain"] for o in tick["choice"]["options"] if o["subject"] == outcome["subject"])
        assert gain == outcome["expected"]
        assert outcome["error"] == pytest.approx(outcome["actual"] - gain)
        assert outcome["after"] == pytest.approx((gain + outcome["actual"]) / 2)
    a, b = actual["second"][0], control["second"][0]
    assert a["mood"] == b["mood"] and a["reserve"] == b["reserve"]
    assert actions(actual["second"])[0]["choice"]["selected"] == "letter"
    assert actions(control["second"])[0]["choice"]["selected"] == "book"
    assert actions(cases["mixed"]["first"])[0]["content"]["actual"] == 0
    assert all(t["content"]["status"] == "unavailable" for t in actions(cases["no_text"]["first"]))
    assert actions(cases["no_text"]["second"])[0]["choice"]["selected"] == "book"
    assert cases["discovery"]["first"] == cases["opposite"]["first"]
    same, changed = cases["discovery"]["second"], cases["new_edition"]["second"]
    assert same[0] == changed[0]
    assert actions(same)[0]["choice"] == actions(changed)[0]["choice"]
    old, new = actions(same)[0]["content"], actions(changed)[0]["content"]
    assert old["samples"] == new["samples"] == 2
    assert old["new"] == 0 and new["new"] == 4 and old["actual"] < 0 < new["actual"]


async def test_only_winner_can_be_read_and_rollback_restores_affect_and_history(tmp_path):
    path, start = tmp_path / "test.db", datetime(2026, 1, 1, 14, tzinfo=UTC)
    async with AutonomousCore(path, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(path, start, positive=True)
    room = library("discovery")
    clock = FixedClock(at + timedelta(minutes=59))
    async with AutonomousCore(path, clock=clock, room=room) as core:
        await Scheduler(core).step()
        await condition(core, reserve=0.36)
        clock.advance(minutes=1)
        with patch.object(VirtualRoom, "read", side_effect=AssertionError("premature read")):
            plan = (await Scheduler(core).step())["content"]
        assert plan["status"] == "pending" and "actual" not in plan
        before = await core._db.load_fast_state(core._scope)
        clock.advance(minutes=1)
        with patch.object(core._db, "log_tick", side_effect=RuntimeError("failed journal")):
            with pytest.raises(RuntimeError, match="failed journal"):
                await Scheduler(core).step()
        assert await core._db.load_fast_state(core._scope) == before
        assert not (await core._db.inspection("table23"))["competition"]["history"]
    async with AutonomousCore(path, clock=clock, room=room) as core:
        with patch.object(VirtualRoom, "read", wraps=room.read) as read:
            tick = await Scheduler(core).step()
            clock.advance(minutes=1)
            replay = await Scheduler(core).step()
            read.assert_called_once_with("book")
        assert tick["content"]["changed"] and not replay["content"]["changed"]
        record = await core._db.inspection("table23")
        assert len(record["competition"]["history"]) == 1
        data = json.dumps([record, tick, replay], ensure_ascii=False)
        assert FRESH not in data and LETTER not in data and "hashes" not in tick["content"]


def test_room_does_not_accept_hidden_rewards_or_orphan_documents():
    data = dict(room_id="lab", table=["book"], drawer=[], shelf=[])
    for doc in (dict(subject="map", text="Unknown."), dict(subject="book", text="Known.", reaction="curiosity")):
        with pytest.raises(ValueError):
            VirtualRoom(**data, documents=[doc])
