"""An ingest that cannot finish now says so, and a slow one cannot turn time back."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import Appraisal, BrainEngine, FixedClock, create_state_store, engine
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.emotions import EmotionalEvent
from kristina_brain.engine import IngestRetryError

NOON = datetime(2026, 12, 19, 12, tzinfo=UTC)
PROFILE = replace(KRISTINA_FIXTURE, timezone="UTC")
APPRAISAL = Appraisal(
    reaction="warmth", intensity=0.8, source_quote="hi", interest_action="keep", topic="", reflection="",
)
EVENT = dict(scope_id="pair", event_id="one", user_input="hi")


@asynccontextmanager
async def session(path):
    brain = BrainEngine(create_state_store(path), profile=PROFILE, clock=FixedClock(NOON))
    brain.appraiser = AsyncMock()
    brain.appraiser.assess_event.return_value = APPRAISAL
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def test_retry_after_a_killed_worker_is_told_to_come_back(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "APPRAISAL_WAIT_SECONDS", 0.05)
    async with session(tmp_path / "brain.db") as brain:
        event = EmotionalEvent.from_message("pair", "one", "hi")
        lease = (event.session_sha256, event.event_id)
        # A killed process leaves its lease behind.
        assert await brain.store.try_claim_appraisal(*lease, event.input_sha256, "dead") == "claimed"
        with pytest.raises(IngestRetryError):
            await asyncio.wait_for(brain.ingest_message(**EVENT), 5)
        brain.appraiser.assess_event.assert_not_awaited()
        # The refusal must not steal the lease, and nothing is lost once it ends.
        assert await brain.store.try_claim_appraisal(*lease, event.input_sha256, "other") == "busy"
        await brain.store.release_appraisal(*lease, "dead")
        assert (await brain.ingest_message(**EVENT))["event_applied"]


async def test_character_edited_during_appraisal_asks_for_a_retry(tmp_path):
    async with session(tmp_path / "brain.db") as brain:
        await brain.set_character("hero", {"display_name": "Before"})
        await brain.bind_scope("pair", "hero")

        async def edit(*args, **kwargs):
            await brain.set_character("hero", {"display_name": "After"})
            return APPRAISAL

        brain.appraiser.assess_event.side_effect = edit
        with pytest.raises(IngestRetryError):
            await brain.ingest_message(**EVENT)
        brain.appraiser.assess_event.side_effect = None
        assert (await brain.ingest_message(**EVENT))["event_applied"]


def test_http_reports_a_retryable_ingest_as_503(tmp_path, monkeypatch):
    async def refuse(*args, **kwargs):
        raise IngestRetryError("retry the event")

    monkeypatch.setattr(BrainEngine, "ingest_message", refuse)
    app = create_control_plane_app(store=create_state_store(tmp_path / "brain.db"), api_key="k")
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/v1/ingest", json=EVENT, headers={"X-API-Key": "k"})
    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) > 0


@pytest.mark.parametrize("affect", [None, "soul"])
async def test_slow_event_does_not_turn_the_schedule_back(tmp_path, affect):
    async with session(tmp_path / "brain.db") as brain:
        async def slow(*args, **kwargs):
            brain.clock.advance(minutes=2)
            await brain.ingest_message(
                scope_id="pair", affect_scope=affect, event_id="quick", user_input="hey", explicit_appraisal=APPRAISAL,
            )
            return APPRAISAL

        brain.appraiser.assess_event.side_effect = slow
        await brain.ingest_message(**EVENT, affect_scope=affect)
        later = NOON + timedelta(minutes=2)
        schedule = await brain.store.get_proactive_schedule("pair")
        assert schedule.last_user_activity == later
        assert schedule.next_opportunity_at == later + timedelta(seconds=PROFILE.proactive_cooldown_seconds)
        assert (await brain.store.get_proactive_schedule(affect or "pair")).last_user_activity == later
