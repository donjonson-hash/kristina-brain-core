"""A change of focus must remain attributable to retained, verified experiences."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment21 import prepare
from kristina_brain.autonomous.experiment22 import _encounter, _probe, experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_switch_and_recovery_without_erasing_the_first_disappointment():
    primary, mirror, book_only, recovery = await experiment()
    for case in (primary, mirror, book_only, recovery):
        assert case["preserved"]
        for step, row in enumerate(case["trace"]):
            assert not row["sent"] and row["working"] == int(row["selected"] is not None)
            assert sum(item["samples"] for item in row["comparison"]["options"]) == step + 4
            if step:
                assert "change22-1-result" in row["evidence"]
    swap = {"letter": "book", "book": "letter", None: None}
    for a, b in zip(primary["trace"], mirror["trace"], strict=True):
        assert a["current"] == b["current"]
        assert swap[a["selected"]] == b["selected"]
    trace = primary["trace"]
    assert [r["selected"] for r in trace[:2]] == ["letter", "letter"]
    assert trace[1]["comparison"]["samples"] is None
    assert trace[2]["selected"] is None
    assert next(r["step"] for r in trace if r["selected"] == "book") == 7
    assert next(r["step"] for r in trace[7:] if r["selected"] == "letter") == 19
    assert not any(r["selected"] == "book" for r in book_only["trace"])
    # After the switch the lab supplies only positive letter responses. The book is untouched.
    assert recovery["trace"][:8] == trace[:8]
    assert all(r["subject"] == "letter" and r["reaction"] == "curiosity" for r in recovery["trace"][8:])
    returned = next(r for r in recovery["trace"][8:] if r["selected"] == "letter")
    letter = next(o for o in returned["comparison"]["options"] if o["object_id"] == "letter")
    assert letter["negative"] == 4 and letter["positive"] == 14


async def test_invalidated_response_never_becomes_a_vote_for_the_opponent(tmp_path):
    clock = FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "check.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await prepare(core, clock, "original")
        assert (await _probe(core, clock, 0))["selected"] == "letter"
        clock.advance(hours=23)
        await _encounter(core, "extra", "letter", "f")
        clock.advance(hours=24)
        assert (await _probe(core, clock, 1))["selected"] == "letter"
        async with core._db.turn():
            await core._db._run(lambda db: db.execute(
                "DELETE FROM autonomous_sources WHERE id='mock.extra-response'"))
        await core.process(dict(id="unverified", type="lab_observation", objects=["letter", "book"], text="Предметы."))
        clock.advance(hours=1)
        tick = await loop.step()
        assert not tick["sent"] and tick["significance"]["selected"] is None
        assert "return_choice" not in tick["significance"]
