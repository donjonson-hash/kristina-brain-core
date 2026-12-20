"""A recombined scene remains a private image, even when each detail has a source."""
import os
from uuid import uuid4

import pytest
from test_impulse import ENABLED
from test_interaction import rest
from test_interest_history import history
from test_preview_isolation import session, snapshot

from kristina_brain import MemoryInterpretation, MemorySource
from kristina_brain.composition import image_cues
from kristina_brain.imagination import Budget
from kristina_brain.interaction import Settings


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "composition.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def reply(brain, scope, key, text, kind, cues):
    at = brain.clock.advance(minutes=1)
    result = await brain.record_assistant_reply(
        scope_id=scope, reply_id=key, reply_text=text, memory_cues=cues,
    )
    assert result["accepted"]
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=key, observer_id="writer", author_id="writer", event_id=key, channel="reply",
        kind=kind, delivery_id=key, occurred_at=at,
    ))


@pytest.mark.parametrize("case,expected", [
    ("separate", "created"), ("old_story", "known"), ("absent", "missing"), ("withdrawn", "missing"),
    ("split", "known"), ("conflict", "incomplete"), ("budget", "budget"), ("context", "created"),
])
async def test_composition_checks_the_journal_beyond_the_selected_branch(database, case, expected):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await history(brain, scope, "three_days")
        if case == "old_story":
            # This whole scene belongs to a different work outside the active theme.
            await reply(brain, scope, "archive", "У причала под дождём я читала вслух.", "fiction",
                        image_cues(detail="rain", place="pier", activity="read"))
        if case in ("split", "conflict"):
            await reply(brain, scope, "ending", "Под дождём я читала вслух.", "fiction",
                        image_cues(detail="rain", activity="read", episode="old"))
            await reply(brain, scope, "beginning", "Я стояла на причале.", "fiction",
                        image_cues(place="pier", episode="old"))
            if case == "conflict":
                await reply(brain, scope, "another", "Я стояла на мосту.", "fiction",
                            image_cues(place="bridge", episode="old"))
        if case == "context":
            await reply(brain, scope, "drawing", "Я часто рисую.", "statement", image_cues(activity="draw"))
            await reply(brain, scope, "singing", "Я часто пою.", "statement", image_cues(activity="sing"))
            await reply(brain, scope, "familiar", "На причале я пела.", "fiction",
                        image_cues(activity="sing", place="pier"))
            await reply(brain, scope, "sound", "Я читала под шум дождя.", "fiction",
                        image_cues(activity="read", detail="rain"))
            await reply(brain, scope, "shore", "Вода стучит по причалу.", "fiction",
                        image_cues(place="pier", detail="rain"))
        await reply(brain, scope, "practice", "По вечерам я читаю вслух.", "statement", image_cues(activity="read"))
        if case != "absent":
            at = brain.clock.advance(minutes=1)
            await brain.ingest_message(scope_id=scope, event_id="weather", user_input="За окном дождь.",
                                       memory_cues=image_cues(detail="rain"))
            saved = await brain.record_memory_source(scope, source=MemorySource(
                source_id="weather", observer_id="writer", author_id="visitor", event_id="weather",
                channel="observation", kind="observed", occurred_at=at,
            ))
            if case == "withdrawn":
                await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                    source_id="weather", source_revision=saved["source"]["revision"], interpretation_id="withdraw",
                    zone="semantic", expected_version=1, meaning_id=None,
                ))
        await reply(brain, scope, "story", "В моём рассказе наступил вечер.", "fiction", ["theme.story"])
        await reply(brain, scope, "place", "Возможно, я окажусь на причале.", "hypothesis",
                    ["theme.story", "topic.a", *image_cues(place="pier")])
        fast = await brain.store.load_fast_state(scope)
        fast["state"]["curiosity"] = 0.85
        await brain.store.save_fast_state_atomic(scope, fast)
        state = await brain.homeostasis.load_state(scope)
        state.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(scope, state)
        config = Settings(compose_imagery=True, imagination_budget=Budget(steps=4 if case == "budget" else 8))
        cycle = await brain.interaction(scope, observer_id="writer", settings=config)
        assert (await cycle.recover(rest)).imagination is None
        brain.clock.advance(minutes=15)
        before = await snapshot(brain.store, scope)
        frame = await cycle.observe()
        assert await cycle.observe() is frame
        view = frame.imagination
        branch, = view.branches
        assert [f.source_id for f in branch.fragments] == ["story", "place"]
        assert view.wish is frame.reading.intention is None
        report = view.composition
        assert report.status == expected
        if expected == "created":
            assert report.image.key == ("read", "pier", "rain")
            assert report.image.origin == "imagination"
            if case == "context":
                assert report.available == 3
                assert report.image.new_pairs == ("activity_place",)
        else:
            assert report.image is None
        assert await snapshot(brain.store, scope) == before
        assert await view.is_current(brain, scope, observer_id="writer")
        brain.clock.advance(minutes=1)
        await brain.ingest_message(scope_id=scope, event_id="new", user_input="Слышишь меня?")
        assert not await view.is_current(brain, scope, observer_id="writer")
        assert (await cycle.observe()).status == "stale"
