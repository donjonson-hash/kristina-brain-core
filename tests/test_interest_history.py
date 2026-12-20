"""Matched opportunities separate sustained curiosity from repeated mentions."""
import os
from datetime import timedelta
from pathlib import Path
from runpy import run_path
from uuid import uuid4

import pytest
from test_impulse import ENABLED
from test_interaction import rest
from test_preview_isolation import NOON, session, snapshot

from kristina_brain import Appraisal, MemoryInterpretation, MemorySource
from kristina_brain.interaction import Settings


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "interest.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def history(brain, scope, case):
    days = {"one_day": (2, 2, 2), "two_days": (1, 1, 2)}.get(case, (0, 1, 2))
    for i, day in enumerate(days):
        at = NOON + timedelta(days=day, minutes=i)
        brain.clock.set_utc(at)
        key, text = f"visit{i}", f"В порту пришвартовалась лодка номер {i}."
        await brain.ingest_message(
            scope_id=scope, event_id=key, user_input=text,
            memory_cues=["topic.a", "topic.c"] if case == "mixed" else ["topic.a"],
            explicit_appraisal=Appraisal("curiosity", 0.7, text, "keep", "лодки", ""),
        )
        saved = await brain.record_memory_source(scope, source=MemorySource(
            source_id=key, observer_id="writer", author_id="visitor", event_id=key, occurred_at=at,
            channel="observation", kind="reported" if case == "reported" else "observed",
        ))
        if case == "withdrawn":
            await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                source_id=key, source_revision=saved["source"]["revision"], interpretation_id=f"withdraw{i}",
                zone="emotional", expected_version=1, meaning_id=None,
            ))
    if case == "old":
        brain.clock.advance(hours=24 * 15)
    if case == "reset":
        await brain.clear_expectations(scope)


@pytest.mark.parametrize("case,expected", [
    ("three_days", "boat"), ("two_days", "boat"), ("one_day", None),
    ("reported", None), ("withdrawn", None), ("reset", None), ("old", None), ("mixed", None), ("two_roots", None),
])
async def test_only_active_curiosity_on_distinct_days_supports_a_choice(database, case, expected):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await history(brain, scope, case)
        for key, line, cues in (
            ("aside", "В другом рассказе пахло сиренью.", ["theme.story"] if case == "two_roots" else []),
            ("story", "В моём рассказе героиня вышла на набережную.", ["theme.story"]),
            ("boat", "Возможно, она сядет в лодку.", ["theme.story", "topic.a"]),
            ("cafe", "Возможно, она зайдёт в кафе.", ["theme.story", "topic.b"]),
        ):
            at = brain.clock.advance(minutes=1)
            sent = await brain.record_assistant_reply(scope_id=scope, reply_id=key, reply_text=line, memory_cues=cues)
            assert sent["accepted"]
            await brain.record_memory_source(scope, source=MemorySource(
                source_id=key, observer_id="writer", author_id="writer", event_id=key, occurred_at=at,
                channel="reply", kind="fiction" if key in ("aside", "story") else "hypothesis", delivery_id=key,
            ))
        fast = await brain.store.load_fast_state(scope)
        fast["state"]["curiosity"] = 0.85
        await brain.store.save_fast_state_atomic(scope, fast)
        state = await brain.homeostasis.load_state(scope)
        state.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(scope, state)
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(selective_imagination=True))
        await cycle.recover(rest)
        brain.clock.advance(minutes=15)
        before = await snapshot(brain.store, scope)
        frame = await cycle.observe()
        view = frame.imagination
        assert {item.source_id for item in view.interest.options} == {"boat", "cafe"}
        if expected is None:
            assert view.status == "quiet" and not view.branches
            assert view.interest.reason == ("ambiguous" if case == "two_roots" else "insufficient")
        else:
            assert view.status == "imagined"
            branch, = view.branches
            assert [f.source_id for f in branch.fragments] == ["story", expected]
        assert view.wish is frame.reading.intention is None
        assert await snapshot(brain.store, scope) == before


async def test_competing_topics_can_interrupt_a_reachable_detail_and_equal_support_abstains(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    example = run_path(str(folder / "thought_interest.py"))
    for arm in ("competing", "equal", "low"):
        path = tmp_path / f"{arm}.db"
        await example["past"](path, example["ARMS"][arm])
        await example["prepare"](path, tuple(example["FUTURES"]), low=arm == "low")
        rows = await example["sample"](path, 1001)
        if arm == "competing":
            assert rows[0]["path"] == ("story", "harbor")
            assert rows[1]["path"] == ("story", "stage") and rows[1]["step"] == "alternative"
            assert {o[0] for o in rows[1]["options"]} == {"tide", "stage", "studio"}
            assert not rows[-1]["path"] and rows[-1]["options"][0][0] == "studio"
        else:
            assert not rows[0]["path"] and rows[0]["reason"] == ("tie" if arm == "equal" else "weak")


async def test_full_candidate_window_cannot_silently_drop_a_rival(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "crowded.db", ENABLED) as brain:
        await history(brain, scope, "three_days")
        for i in range(17):
            key = f"node{i}"
            at = brain.clock.advance(minutes=1)
            cues = ["theme.story"] if i == 16 else ["theme.story", "topic.a" if i == 15 else "topic.b"]
            await brain.record_assistant_reply(scope_id=scope, reply_id=key, reply_text="Фрагмент.", memory_cues=cues)
            await brain.record_memory_source(scope, source=MemorySource(
                source_id=key, observer_id="writer", author_id="writer", event_id=key,
                channel="reply", kind="fiction" if i == 16 else "hypothesis", delivery_id=key,
                occurred_at=at + timedelta(days=1) if i == 14 else at,
            ))
        state = await brain.homeostasis.load_state(scope)
        state.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(scope, state)
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(selective_imagination=True))
        await cycle.recover(rest)
        brain.clock.advance(minutes=15)
        view = (await cycle.observe()).imagination
        assert view.status == "unavailable" and view.interest.reason == "incomplete" and not view.branches
