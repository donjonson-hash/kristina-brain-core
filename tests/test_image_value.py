"""Only sustained curiosity about both familiar links can bring back a private image."""
import os
from datetime import timedelta
from uuid import uuid4

import pytest
from test_composition import reply
from test_impulse import ENABLED
from test_interaction import rest
from test_interest_history import history
from test_preview_isolation import NOON, session, snapshot

from kristina_brain import Appraisal, MemoryInterpretation, MemorySource
from kristina_brain.composition import image_cues
from kristina_brain.interaction import Settings


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "image_value.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def observation(brain, scope, key, text, cues, appraisal=None):
    at = brain.clock.advance(minutes=1)
    await brain.ingest_message(scope_id=scope, event_id=key, user_input=text, memory_cues=cues,
                               explicit_appraisal=appraisal)
    saved = await brain.record_memory_source(scope, source=MemorySource(
        source_id=key, observer_id="writer", author_id="visitor", event_id=key, occurred_at=at,
        channel="observation", kind="observed",
    ))
    return saved["source"]["revision"]


async def prepare(brain, scope, case, *, affective_revisit=False, timed_revisit=False):
    brain.clock.set_utc(NOON - timedelta(days=3))
    for day in range(2):
        if day and case != "one_day":
            brain.clock.advance(hours=24)
        if case in ("vary", "known"):
            fog = f"Туман скрывает причал номер {day + 1}."
            await observation(brain, scope, f"fog{day}", fog, image_cues(place="pier", detail="fog"),
                              Appraisal("curiosity", 0.7, fog, "keep", "", ""))
        for name, text, cues in (
            ("sound", f"Под шум дождя читают главу {day + 1}.", image_cues(activity="read", detail="rain")),
            ("shore", f"Дождь стучит по настилу причала номер {day + 1}.", image_cues(place="pier", detail="rain")),
        ):
            key = f"{name}{day}"
            revision = await observation(brain, scope, key, text, cues, Appraisal("curiosity", 0.7, text, "keep", "", ""))
            if name == "shore" and case == "withdrawn":
                await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                    source_id=key, source_revision=revision, interpretation_id=f"withdraw{day}",
                    zone="emotional", expected_version=1, meaning_id=None,
                ))

    await history(brain, scope, "three_days")
    await reply(brain, scope, "practice", "По вечерам я читаю вслух.", "statement", image_cues(activity="read"))
    await observation(brain, scope, "weather", "За окном дождь.", image_cues(detail="rain"))
    if case in ("vary", "unsupported", "known"):
        await observation(brain, scope, "haze", "Утром опустился туман.", image_cues(detail="fog"))
    if case == "known":
        await reply(brain, scope, "archive", "В тумане на причале я читала вслух.", "fiction",
                    image_cues(activity="read", place="pier", detail="fog"))
    await reply(brain, scope, "story", "В моём рассказе наступил вечер.", "fiction", ["theme.story"])
    await reply(brain, scope, "place", "Возможно, я окажусь на причале.", "hypothesis",
                ["theme.story", "topic.a", *image_cues(place="pier")])
    fast = await brain.store.load_fast_state(scope)
    fast["state"]["curiosity"] = 0.85
    await brain.store.save_fast_state_atomic(scope, fast)
    state = await brain.homeostasis.load_state(scope)
    state.energy.v_cognitive = 0.965
    await brain.homeostasis.save_state(scope, state)
    settings = Settings(value_imagery=not (affective_revisit or timed_revisit),
                        affective_revisit=affective_revisit, timed_revisit=timed_revisit)
    cycle = await brain.interaction(scope, observer_id="writer", settings=settings)
    await cycle.recover(rest)
    brain.clock.advance(minutes=15)
    return cycle


@pytest.mark.parametrize("case,expected", [
    ("two_days", "returned"), ("one_day", "weak"), ("withdrawn", "weak"), ("late", "expired"),
])
async def test_delayed_revisit_requires_active_interest_and_never_writes(database, case, expected):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle = await prepare(brain, scope, case)
        before = await snapshot(brain.store, scope)
        image = (await cycle.observe()).imagination.composition.image
        assert image.key == ("read", "pier", "rain")
        assert image.new_pairs == ("activity_place",)

        brain.clock.advance(hours=9 if case == "late" else 3)
        frame = await cycle.observe()
        assert frame.revisit.status == expected
        assert frame.imagination is frame.reading is frame.outreach is None
        assert await cycle.observe() is frame
        if expected == "returned":
            assert frame.revisit.image is image
            assert await frame.revisit.is_current(brain, scope, observer_id="writer")
            assert not await frame.revisit.is_current(brain, scope, observer_id="stranger")
            brain.clock.advance(minutes=1)
            spent = await cycle.observe()
            assert spent.revisit.status == "spent" and spent.revisit.image is None
            brain.clock.set_utc(frame.at)
            assert not await frame.revisit.is_current(brain, scope, observer_id="writer")
            with pytest.raises(ValueError):
                await cycle.observe()
        else:
            assert frame.revisit.image is None
        assert await snapshot(brain.store, scope) == before


async def test_withdrawing_a_donor_invalidates_the_pending_image(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle = await prepare(brain, scope, "two_days")
        detail = (await cycle.observe()).imagination.composition.image.detail
        brain.clock.advance(hours=1)
        await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
            source_id=detail.source_id, source_revision=detail.revision, interpretation_id="withdraw",
            zone="semantic", expected_version=1, meaning_id=None,
        ))
        brain.clock.advance(hours=2)
        frame = await cycle.observe()
        assert frame.status == "stale"
        assert frame.revisit is frame.imagination is frame.reading is frame.outreach is None


@pytest.mark.parametrize("case", ["vary", "unsupported", "known"])
async def test_variation_keeps_the_original_and_excludes_past_fiction(database, case):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle = await prepare(brain, scope, case)
        original = (await cycle.observe()).imagination.composition.image
        brain.clock.advance(hours=3)
        result = (await cycle.observe()).revisit
        assert result.image is original and original.key == ("read", "pier", "rain")
        if case == "vary":
            variation = result.variation.image
            assert variation.key == ("read", "pier", "fog")
            assert variation.detail.source_id == "haze"
            assert (variation.activity, variation.place) == (original.activity, original.place)
            assert variation.origin == "imagination"
        else:
            assert result.variation.image is None
            if case == "known":
                assert result.variation.recalled == 1
            else:
                assert result.variation.status == "unsupported"
