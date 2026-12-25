"""A statement can motivate one private inspection. Only a paid observation supplies a result."""
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment24 import _copy
from kristina_brain.autonomous.experiment27 import condition, prepare
from kristina_brain.autonomous.experiment30 import experiment, library
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


async def test_matched_worlds_can_diverge_only_after_the_check():
    cases = {r["case"]: r for r in await experiment()}
    traces = {name: [t["verification"] for t in r["trace"]] for name, r in cases.items()}
    yes, no = cases["confirmed"], cases["absent"]
    assert yes["trace"][:3] == no["trace"][:3]
    assert yes["memory"] == no["memory"] and no["memory"]["locations"] == {"book": "drawer"}
    assert yes["content"]["actual"] == cases["aligned"]["content"]["actual"]
    assert [x["status"] for x in traces["confirmed"][:4]] == ["idle", "noticed", "planned", "confirmed"]
    assert traces["absent"][3]["status"] == "absent"
    for name, steps in traces.items():
        payments = [step["debited"] for step in steps if step["debited"]]
        assert payments == ([0.035] if name in {"confirmed", "absent", "recover", "letter"} else [])
    assert traces["aligned"][-1]["status"] == "aligned"
    assert traces["question"][-1]["status"] == "idle"
    assert traces["decline"][2]["status"] == "declined"
    assert traces["reconsider"][2] == traces["confirmed"][2]
    assert traces["reconsider"][3]["status"] == "declined"
    assert traces["withdrawn"][3]["status"] == "cancelled"
    assert traces["depleted"][-1]["reason"] == "insufficient_reserve"
    recovered = cases["recover"]["trace"]
    plan = next(t for t in recovered if t["verification"]["status"] == "planned")
    visit = next(t for t in recovered if t["verification"]["debited"])
    assert recovered[2]["verification"]["reason"] == "insufficient_reserve"
    assert plan["minute"] > 62 and plan["reserve"] >= 0.35 and visit["minute"] == plan["minute"] + 1
    letter = traces["letter"][-1]
    assert (letter["document"], letter["subject"], letter["previous"], letter["reported"]) == ("letter", "book", "table", "shelf")
    public = json.dumps(cases, ensure_ascii=False)
    assert all(key not in public for key in ('"seen"', '"receipt"', '"hashes"', "Книга находится"))


async def test_plan_survives_restart_rollback_and_source_change_without_blind_replay(tmp_path):
    path = tmp_path / "trial.db"
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(path, start, positive=True)
    room = library("absent", 60)
    clock.set_utc(at + timedelta(minutes=59))
    async with AutonomousCore(path, clock=clock, room=room) as core:
        loop = Scheduler(core)
        await loop.step()
        await condition(core, reserve=0.41)
        with patch.object(VirtualRoom, "inspect", wraps=room.inspect) as inspect:
            for _ in range(3):
                clock.advance(minutes=1)
                tick = await loop.step()
            assert tick["verification"]["status"] == "planned"
            inspect.assert_called_once_with("table")
        before = await core._brain.homeostasis.load_state(core._scope)
    broken = tmp_path / "broken.db"
    _copy(path, broken)
    clock.advance(minutes=1)
    with patch.object(VirtualRoom, "read", side_effect=AssertionError("unexpected reread")):
        async with AutonomousCore(broken, clock=clock, room=room) as core:
            async with core._db.turn():
                item = await core._db.inspection("table23")
                item["competition"]["history"][-1]["reading"]["facts"][0]["current"] = "shelf"
                await core._db.save_inspection("table23", item)
            with patch.object(VirtualRoom, "inspect", side_effect=AssertionError("invalid evidence")):
                state = (await Scheduler(core).step())["verification"]
                assert state["status"] == "cancelled" and not state["debited"]
        async with AutonomousCore(path, clock=clock, room=room) as core:
            with patch.object(core._db, "log_tick", side_effect=RuntimeError("journal unavailable")):
                with pytest.raises(RuntimeError, match="journal unavailable"):
                    await Scheduler(core).step()
            saved = (await core._db.inspection("table23"))["competition"]["history"][-1]["verification"]
            assert saved["status"] == "planned" and "receipt" not in saved
            assert (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive == before.energy.v_cognitive
        with patch.object(VirtualRoom, "inspect", wraps=room.inspect) as inspect:
            for i in range(2):
                async with AutonomousCore(path, clock=clock, room=room) as core:
                    tick = await Scheduler(core).step()
                    state = tick["verification"]
                    assert state["status"] == "absent" and state["debited"] == (0.035 if i == 0 else 0)
                    saved = (await core._db.inspection("table23"))["competition"]["history"][-1]["verification"]
                    receipt = saved["receipt"]
                    assert receipt["seen"] == ["letter"] and receipt["place"] == "drawer"
                    assert receipt["before"] - receipt["after"] == pytest.approx(saved["spent"])
                    if i == 0:
                        assert tick["rails"]["v_cognitive"] == pytest.approx(receipt["after"])
                clock.advance(minutes=1)
            inspect.assert_called_once_with("drawer")


def test_a_later_document_uses_the_last_check_of_its_subject():
    from kristina_brain.autonomous.verification import notice

    book = dict(subject="book", place="table", at="first", observed=True, debit=0.035)
    receipt = dict(place="shelf", seen=["book"], at="check", before=0.4, after=0.365)
    check = dict(subject="book", reported="shelf", status="confirmed", receipt=receipt, spent=0.035)
    letter = dict(subject="letter", place="drawer", at="second", observed=True, debit=0.035, verification=check)
    claim = dict(subject="book", current="shelf", status="confirmed")
    chart = dict(subject="map", place="table", at="third", observed=True, debit=0.035, reading=dict(facts=[claim]))
    assert notice([book, letter, chart])["status"] == "aligned"
    check["status"] = "absent"
    receipt["seen"] = []
    assert notice([book, letter, chart]) is None
