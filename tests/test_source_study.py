"""A source's evidence must survive reopening without leaking or manufacturing observations."""
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment27 import condition, prepare
from kristina_brain.autonomous.experiment31 import OTHER, SENDER, experiment, room
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import Document, VirtualRoom
from kristina_brain.clock import FixedClock


async def test_sixth_letter_changes_decision_only_with_checked_history():
    cases = {row["case"]: row for row in await experiment()}
    high, low = (cases[name]["sixth"] for name in ("supported", "uncertain"))
    for name, case in cases.items():
        for day in case["history"]:
            assert sum(t["debited"] > 0 for t in day["trace"]) == 1
            assert day["trace"][-1]["trust"]["after"] == day["after"]["probability"]
            assert day["after"]["confirmed"] + day["after"]["absent"] == day["day"]
        sixth = case["sixth"]
        assert sum(t["reading"] for t in sixth["trace"]) == 1
        assert sixth["trace"][-1]["status"] in ("declined", "confirmed", "idle")
        if name in ("free_supported", "free_uncertain"):
            assert sixth["trace"][2]["readiness"] != high["trace"][2]["readiness"]
    assert high["before"]["probability"] == pytest.approx(5 / 7)
    assert low["before"]["probability"] == pytest.approx(2 / 7)
    a, b = high["trace"][2], low["trace"][2]
    for k in ("reported", "previous", "document", "cost", "reserve", "readiness"):
        assert a[k] == b[k]
    assert a["gain"] < a["cost"] < b["gain"]
    assert a["status"] == "declined" and high["before"] == high["after"]
    assert b["status"] == "planned" and low["after"]["probability"] == 0.375
    assert low["trace"][-1]["status"] == "confirmed"
    recovery = cases["recovery"]
    assert [r["after"]["probability"] for r in recovery["history"]] == pytest.approx([1/3, 1/2, 3/5, 2/3, 5/7])
    for key in ("confirmed", "absent", "probability"):
        assert recovery["sixth"]["before"][key] == high["before"][key]
    assert recovery["sixth"]["before"]["effective"] > high["before"]["effective"]
    other = cases["new_source"]["sixth"]
    assert other["before"]["probability"] == 0.5 and other["after"]["confirmed"] == 1
    assert other["original"] == high["before"]
    replay = cases["reread"]["sixth"]
    assert replay["before"] == replay["after"] == high["before"]
    assert all(t["status"] == "idle" for t in replay["trace"])
    assert cases["high_interest"]["sixth"]["after"]["probability"] == 0.75
    public = json.dumps(cases, ensure_ascii=False)
    assert all(token not in public for token in (SENDER, OTHER, "note-1", "Письмо перенесли", "receipt"))


async def test_failed_tick_and_invalid_receipt_never_teach_the_source(tmp_path):
    path = tmp_path / "source.db"
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(path, start)
    clock.set_utc(at + timedelta(minutes=59))
    initial = room(1, SENDER)
    async with AutonomousCore(path, clock=clock, room=initial) as core:
        loop = Scheduler(core)
        await loop.step()
        await condition(core, reserve=0.41)
        for _ in range(3):
            clock.advance(minutes=1)
            tick = await loop.step()
        assert tick["verification"]["status"] == "planned"
    clock.advance(minutes=1)
    moved = room(1, SENDER, moved=True)
    # A different document can now occupy the slot. Credit belongs to the paid reading.
    changed = room(1, OTHER, moved=True)
    with patch.object(VirtualRoom, "read", side_effect=AssertionError("unpaid read")):
        async with AutonomousCore(path, clock=clock, room=changed) as core:
            with patch.object(core._db, "log_tick", side_effect=RuntimeError("rollback")):
                with pytest.raises(RuntimeError, match="rollback"):
                    await Scheduler(core).step()
            assert (await core.source_trust(SENDER))["probability"] == 0.5
        async with AutonomousCore(path, clock=clock, room=changed) as core:
            tick = await Scheduler(core).step()
            assert tick["verification"]["trust"]["after"] == pytest.approx(2/3)
            assert (await core.source_trust(OTHER))["confirmed"] == 0
        async with AutonomousCore(path, clock=clock, room=moved.model_copy(update={"room_id": "other"})) as core:
            assert (await core.source_trust(SENDER))["confirmed"] == 0
        async with AutonomousCore(path, clock=clock, room=moved) as core:
            assert (await core.source_trust(SENDER))["confirmed"] == 1
            async with core._db.turn():
                item = await core._db.inspection("table23")
                item["competition"]["history"][0]["verification"]["receipt"]["seen"] = []
                await core._db.save_inspection("table23", item)
            assert await core.source_trust(SENDER) == {"status": "unavailable"}


def test_no_partial_identity_or_preassigned_reputation():
    for invalid in (dict(source_id=SENDER), dict(message_id="m1"),
                    dict(source_id=SENDER, message_id="m1", trust=0.99)):
        with pytest.raises(ValueError):
            Document(subject="letter", text="Письмо на столе.", **invalid)
