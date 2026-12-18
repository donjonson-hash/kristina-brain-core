"""Integration checks of autonomous attention, provenance and explicit corrections."""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.expectations import ExpectationConflict

NOW = datetime(2026, 1, 4, 18, tzinfo=UTC)
TARGET = {"subject": "cup", "relation": "contains", "value": "tea"}


@asynccontextmanager
async def session(database, routing=True):
    brain = BrainEngine(
        AsyncSQLiteStateStore(database), profile=replace(DEFAULT_PROFILE, memory_routing=routing), clock=FixedClock(NOW),
    )
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


def incoming(kind, event="step"):
    return MemorySource(
        source_id="in." + event, observer_id="writer", author_id="host", channel="observation",
        event_id=event, kind=kind, occurred_at=NOW,
    )


def own(kind):
    return MemorySource(
        source_id="out.one", observer_id="writer", author_id="writer", channel="reply",
        event_id="one", delivery_id="receipt", kind=kind, occurred_at=NOW,
    )


class MemoryRouting(IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "memory.db"

    async def test_first_words_story_and_promise_across_restart(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "autonomous_memory.py"
        await run_path(str(example))["replay"](self.db)

    async def test_same_instruction_has_different_authority_and_one_attention_slot(self):
        text = "Сначала согрей чашку, затем завари чай."
        async with session(self.db) as brain:
            for kind in ("observed", "confirmed", "reported", "uncertain", "hypothesis", "dream", "fiction", "synthetic"):
                scope = f"story:{kind}"
                await brain.ingest_message(
                    scope_id=scope, event_id="step", user_input=text, memory_cues=["tea", "cup"], affect_scope="soul",
                )
                await brain.record_memory_source(scope, source=incoming(kind))
                notes = (await brain.memory_source(scope, source_id="in.step"))["interpretations"]
                zones = {n["zone"] for n in notes}
                assert "working" in zones
                assert ("creative" in zones) == (kind in {"dream", "fiction"})
                assert text not in str(notes)
                if kind == "synthetic":
                    await brain.observe_scene(scope, event_id="step", source=kind, cues=["tea"], facts=[TARGET])
                    assert not (await brain.recall_memory(scope, cues=["tea"]))["working"]
                    continue
                before = await brain.recall_memory(scope, cues=["tea"], probe=[TARGET])
                assert before["probe"]["status"] == "unknown"
                assert len(before["working"]) == 1
                assert before["working"][0]["origin"]["kind"] == kind
                if kind not in {"observed", "confirmed"}:
                    assert not {"semantic", "procedural", "prospective"} & zones
                    continue
                assert {"semantic", "procedural"} <= zones
                await brain.observe_scene(scope, event_id="step", source=kind, facts=[TARGET])
                prior = await brain.store.get_expectation_state(scope)
                after = await brain.recall_memory(scope, cues=["tea", "cup"], probe=[TARGET])
                assert after["probe"]["status"] == "verified"
                (row,) = after["working"]
                assert row["zone"] == "scene" and row["reason"] == "evidence"
                assert row["origin"]["source_id"] == "in.step" and set(row["zones"]) == zones
                assert await brain.store.get_expectation_state(scope) == prior
                next_turn = await brain.ingest_message(
                    scope_id=scope, event_id="more", user_input="Как повторить по шагам?", affect_scope="soul",
                )
                assert next_turn["memory"]["working"][0]["reason"] == "direct"

    async def test_withdrawing_an_automatic_link_survives_retries_but_keeps_the_original(self):
        async with session(self.db) as brain:
            await brain.ingest_message(scope_id="s", event_id="step", user_input="Hi", memory_cues=["paper"])
            saved = await brain.record_memory_source("s", source=incoming("reported"))
            version = saved["source"]["revision"]
            await brain.interpret_memory("s", interpretation=MemoryInterpretation(
                source_id="in.step", source_revision=version, interpretation_id="edit", zone="associative",
                meaning_id=None, expected_version=1,
            ))
            assert not (await brain.record_memory_source("s", source=incoming("reported")))["applied"]
            assert not (await brain.recall_memory("s", cues=["paper"]))["working"]
            view = await brain.memory_source("s", source_id="in.step")
            assert view["source"] == saved["source"]
            assert [n["meaning_id"] for n in view["interpretations"] if n["zone"] == "associative"] == [
                "linked-cues", None,
            ]

    async def test_tentative_words_and_structured_plans_do_not_send_or_confirm(self):
        async with session(self.db) as brain:
            for case, text, kind in (
                ("cancel", "Я не обещаю вернуться.", "statement"),
                ("imaginary", "Я обещаю вернуться.", "dream"),
                ("explicit", "Договорились.", "statement"),
            ):
                await brain.record_assistant_reply(scope_id=case, reply_id="one", reply_text=text, memory_cues=["cup"])
                assert not (await brain.recall_memory(case, cues=["cup"]))["working"]
                await brain.record_memory_source(case, source=own(kind))
                entry = await brain.memory_source(case, source_id="out.one")
                assert not any(n["zone"] == "prospective" for n in entry["interpretations"])
                assert not entry["intentions"]
            with self.assertRaises(ExpectationConflict):
                await brain.remember_intention(
                    "imaginary", reply_id="one", intention_id="plan", topic="cup", target=TARGET, not_before_tick=5,
                )
            await brain.remember_intention(
                "explicit", reply_id="one", intention_id="plan", topic="cup", target=TARGET, not_before_tick=5,
            )
            early = (await brain.ingest_message(
                scope_id="explicit", event_id="two", user_input="Что ты обещала?", memory_tick=4,
            ))["memory"]
            (reference,) = early["working"]
            assert reference["source_id"] == "out.one" and "prospective" in reference["zones"]
            assert reference["zone"] == "association" and early["attention"]["mode"] == "verify"
            ready = await brain.recall_memory("explicit", cues=["cup"], tick=5, probe=[TARGET])
            (item,) = ready["working"]
            assert item["zone"] == "prospective" and "prospective" in item["zones"]
            assert ready["probe"]["status"] == "unknown"
            assert (await brain.memory_source("explicit", source_id="out.one"))["intentions"][0]["status"] == "pending"
