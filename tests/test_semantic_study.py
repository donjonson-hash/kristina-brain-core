"""Distinguish wording from knowledge without turning a report into a sighting."""
import json
from datetime import UTC, datetime
from unittest.mock import patch

from kristina_brain.autonomous import AutonomousCore, semantic
from kristina_brain.autonomous.experiment27 import prepare
from kristina_brain.autonomous.experiment28 import round_of_choices
from kristina_brain.autonomous.experiment29 import FIRST, MOVE, TIMELINE, experiment, library
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


def paid(row, encounter="first"):
    return [t for t in row[encounter] if t["choice"].get("debited")]


async def test_same_lexical_novelty_different_knowledge_and_next_choice():
    cases = {r["case"]: r for r in await experiment()}
    timeline = cases["timeline"]
    assert all(r["first"][0] == timeline["first"][0] for r in cases.values())
    initial = paid(timeline)[0]["content"]
    assert (initial["lexical_new"], initial["new"], initial["total"]) == (3, 2, 3)
    assert [x["status"] for x in initial["facts"]] == ["new", "confirmed", "changed"]
    assert timeline["memory"]["locations"] == {"book": "drawer"}
    assert timeline["recalled"] == timeline["memory"]
    again = next(t["content"] for t in paid(timeline, "second") if t["choice"]["selected"] == "book")
    assert again["replayed"] and again["new"] == 0 and not again["facts"]
    literal, same, moved = (paid(cases[k]) for k in ("literal", "paraphrase", "move"))
    assert same[0]["content"]["lexical_new"] == moved[0]["content"]["lexical_new"] == 2
    assert literal[0]["content"]["new"] == same[0]["content"]["new"] == 1
    assert literal[0]["content"]["actual"] == same[0]["content"]["actual"] == 0
    assert moved[0]["content"]["new"] == 2 and moved[0]["content"]["actual"] > 0
    assert literal[1]["choice"]["selected"] == same[1]["choice"]["selected"] == "letter"
    assert moved[1]["choice"]["selected"] == "map"
    conflict = cases["conflict"]["memory"]
    assert conflict["history"][-1]["status"] == "conflict" and conflict["locations"] == {"book": "shelf"}
    assert [x["current"] for x in cases["return"]["memory"]["history"]] == ["shelf", "shelf", "drawer", "shelf"]
    history = cases["across"]["memory"]["history"]
    assert [(x["document"], x["status"]) for x in history[-2:]] == [("letter", "confirmed"), ("letter", "changed")]
    assert not cases["unsupported"]["memory"]["history"]
    public = json.dumps(cases, ensure_ascii=False)
    assert FIRST not in public and "hashes" not in public and "claims" not in public


def test_only_whole_declarations_change_reports_and_reopening_cannot_undo_a_later_move():
    memory = semantic.Memory()
    _, claims, _ = semantic.parse("Книга на полке?! Книга не на полке. Возможно, книга на столе. "
                                  "«Книга на столе». Карта будет на полке. Письмо лежало в ящике.")
    assert not claims
    claims = semantic.parse("НА ПОЛКЕ  ЛЕЖИТ Карта! Письмо в ящике. " + TIMELINE)[1]
    memory.apply("book", claims)
    memory.apply("letter", semantic.parse("Книгу перенесли на стол. Карту положили в ящик.")[1])
    memory.apply("book", claims)
    assert memory.locations == {"map": "drawer", "letter": "drawer", "book": "table"}


async def test_recall_verifies_committed_source_and_is_scoped_without_another_read(tmp_path):
    path, start = tmp_path / "semantic.db", datetime(2026, 1, 1, 14, tzinfo=UTC)
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(path, start, positive=True)
    room = library("timeline")
    await round_of_choices(path, at, room)
    clock.set_utc(at)
    clock.advance(hours=3)
    with patch.object(VirtualRoom, "read", side_effect=AssertionError("read during recall")):
        async with AutonomousCore(path, clock=clock, room=room.model_copy(update={"room_id": "elsewhere"})) as core:
            assert not (await core.semantic_memory())["history"]
        async with AutonomousCore(path, clock=clock, room=room) as core:
            assert (await core.semantic_memory())["locations"] == {"book": "drawer"}
            assert "book" in room.inspect("table") and "book" not in room.inspect("drawer")
            async with core._db.turn():
                item = await core._db.inspection("table23")
                assert MOVE not in json.dumps(item, ensure_ascii=False)
                item["competition"]["history"][0]["reading"]["facts"][-1]["current"] = "shelf"
                await core._db.save_inspection("table23", item)
            assert await core.semantic_memory() == {"status": "unavailable"}
