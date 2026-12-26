"""Only a confirmed proactive delivery opens an observation window."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import Appraisal, BrainEngine, FixedClock, create_state_store
from kristina_brain.state_store import ProactiveScheduleRecord

NOON = datetime(2026, 12, 19, 12, tzinfo=UTC)
PROFILE = replace(
    KRISTINA_FIXTURE, timezone="UTC", proactive_threshold=0.05,
    adaptive_learning=True, learning_reply_window_hours=4.0,
)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "delivery.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


@asynccontextmanager
async def session(database, at=NOON):
    brain = BrainEngine(create_state_store(database), profile=PROFILE, clock=FixedClock(at))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def reply(brain, pair):
    return await brain.ingest_message(
        scope_id=pair, event_id=uuid4().hex, user_input="спасибо",
        explicit_appraisal=Appraisal(
            reaction="warmth", intensity=0.8, source_quote="спасибо",
            interest_action="keep", topic="", reflection="",
        ),
    )


async def pulses(brain, pair):
    graph = await brain.store.load_neural_graph(pair)
    return (graph or {}).get("pulse_seq", 0)


@pytest.mark.parametrize("origin", ["claim", "heartbeat", "legacy_schedule"])
async def test_unconfirmed_attempt_neither_rewards_nor_penalizes(database, origin):
    talking, silent = uuid4().hex, uuid4().hex
    async with session(database) as brain:
        for pair in (talking, silent):
            if origin == "legacy_schedule":
                # An upgrade cannot tell whether an old slot led to an actual send.
                await brain.store.upsert_proactive_schedule(
                    ProactiveScheduleRecord(pair, None, NOON, NOON + timedelta(hours=2), 1)
                )
            elif origin == "heartbeat":
                result = await brain.heartbeat_tick(pair, commit_proactive_send=True)
                assert result["effective_decision"]["action"] == "message" and result["reservation_id"]
            else:
                result = await brain.claim_proactive_slot(pair)
                assert result["claimed"] and result["reservation_id"]
            assert await pulses(brain, pair) == 0
        brain.clock.advance(minutes=1)
        assert (await reply(brain, talking))["learning_outcome"] is None
        brain.clock.advance(hours=5)
        assert (await brain.heartbeat_tick(silent))["learning"]["outcome"] is None
        for pair in (talking, silent):
            assert (await brain.get_learning_status(pair))["pending_outcomes"] == 0


async def test_concurrent_receipts_and_replay_after_restart_apply_once(database):
    pair = uuid4().hex
    async with session(database) as first, session(database) as second:
        slot = await first.heartbeat_tick(pair, commit_proactive_send=True)
        receipt = dict(reservation_id=slot["reservation_id"], delivery_id="transport-1")
        delivered_at = first.clock.advance(minutes=1)
        second.clock.set_utc(delivered_at)
        results = await asyncio.wait_for(asyncio.gather(
            first.confirm_proactive_delivery(pair, **receipt),
            second.confirm_proactive_delivery(pair, **receipt),
        ), timeout=10)
        assert sorted((r["applied"], r["duplicate"]) for r in results) == [(False, True), (True, False)]
        assert await pulses(second, pair) == 0

    async with session(database, delivered_at + timedelta(minutes=1)) as restarted:
        again = await restarted.confirm_proactive_delivery(pair, **receipt)
        assert again["duplicate"] and not again["applied"]
        assert await pulses(restarted, pair) == 0
        assert (await restarted.store.get_proactive_schedule(pair)).proactive_count_24h == 1
        assert (await reply(restarted, pair))["learning_outcome"]["outcome"] == "replied"
        assert (await restarted.confirm_proactive_delivery(pair, **receipt))["duplicate"]
        restarted.clock.advance(minutes=1)
        assert (await reply(restarted, pair))["learning_outcome"] is None
        status = await restarted.get_learning_status(pair)
        assert status["pending_outcomes"] == 0
        assert datetime.fromisoformat(status["recent_outcomes"][0]["proactive_at"]) == delivered_at


async def test_cancel_and_receipt_are_terminal_and_scoped(database):
    pair, other = uuid4().hex, uuid4().hex
    async with session(database) as brain:
        slot = (await brain.claim_proactive_slot(pair))["reservation_id"]
        receipt = dict(reservation_id=slot, delivery_id="transport-1")
        with pytest.raises(ValueError):
            await brain.confirm_proactive_delivery(other, **receipt)
        assert (await brain.confirm_proactive_delivery(pair, **receipt))["applied"]
        with pytest.raises(ValueError):
            await brain.confirm_proactive_delivery(pair, reservation_id=slot, delivery_id="conflict")
        with pytest.raises(ValueError):
            await brain.cancel_proactive_slot(pair, reservation_id=slot)

        pending = (await brain.claim_proactive_slot(other))["reservation_id"]
        cancelled = await brain.cancel_proactive_slot(other, reservation_id=pending)
        assert cancelled["applied"] and not cancelled["duplicate"]
        repeat = await brain.cancel_proactive_slot(other, reservation_id=pending)
        assert repeat["duplicate"] and not repeat["applied"]
        with pytest.raises(ValueError):
            await brain.confirm_proactive_delivery(other, reservation_id=pending, delivery_id="transport-2")
        assert await pulses(brain, other) == 0
        brain.clock.advance(minutes=1)
        assert (await reply(brain, other))["learning_outcome"] is None


async def test_failed_confirmation_rolls_back_receipt(database):
    pair = uuid4().hex
    async with session(database) as brain:
        slot = (await brain.claim_proactive_slot(pair))["reservation_id"]
        receipt = dict(reservation_id=slot, delivery_id="transport-1")
        write = brain.store.save_proactive_contact

        async def fail_after_write(*args, **kwargs):
            await write(*args, **kwargs)
            raise RuntimeError("failure after receipt")

        with patch.object(brain.store, "save_proactive_contact", fail_after_write), pytest.raises(RuntimeError, match="after receipt"):
            await brain.confirm_proactive_delivery(pair, **receipt)
    async with session(database) as restarted:
        assert await pulses(restarted, pair) == 0
        assert (await restarted.confirm_proactive_delivery(pair, **receipt))["applied"]
        assert await pulses(restarted, pair) == 0
        assert (await restarted.store.get_proactive_schedule(pair)).proactive_count_24h == 1


async def test_late_reply_and_timeout_race_records_one_observation(database):
    pair = uuid4().hex
    async with session(database) as first, session(database) as second:
        slot = (await first.claim_proactive_slot(pair))["reservation_id"]
        await first.confirm_proactive_delivery(pair, reservation_id=slot, delivery_id="transport-1")
        first.clock.advance(hours=5)
        second.clock.advance(hours=5)
        turn, tick = await asyncio.wait_for(asyncio.gather(
            reply(first, pair), second.heartbeat_tick(pair),
        ), timeout=10)
        outcomes = [turn["learning_outcome"], tick["learning"]["outcome"]]
        assert [o["outcome"] for o in outcomes if o] == ["no_reply_in_window"]
        status = await second.get_learning_status(pair)
        assert status["pending_outcomes"] == 0 and status["pending_reward_mean"] == 0
        assert len(status["recent_outcomes"]) == 1


async def test_new_attempt_cannot_replace_a_confirmed_delivery(database):
    pair = uuid4().hex
    async with session(database) as brain:
        slot = (await brain.claim_proactive_slot(pair))["reservation_id"]
        await brain.confirm_proactive_delivery(pair, reservation_id=slot, delivery_id="transport-1")
        brain.clock.advance(hours=3)
        later = (await brain.claim_proactive_slot(pair))["reservation_id"]
        with pytest.raises(ValueError):
            await brain.confirm_proactive_delivery(pair, reservation_id=later, delivery_id="transport-1")
        brain.clock.advance(minutes=1)
        assert (await reply(brain, pair))["learning_outcome"]["outcome"] == "replied"
        status = await brain.get_learning_status(pair)
        assert datetime.fromisoformat(status["recent_outcomes"][0]["proactive_at"]) == NOON
        assert (await brain.store.get_proactive_schedule(pair)).proactive_count_24h == 2


async def test_superseded_reservation_cannot_consume_the_current_receipt(database):
    pair = uuid4().hex
    async with session(database) as brain:
        old = (await brain.claim_proactive_slot(pair))["reservation_id"]
        brain.clock.advance(hours=3)
        current = (await brain.claim_proactive_slot(pair))["reservation_id"]
        assert current != old
        with pytest.raises(ValueError):
            await brain.confirm_proactive_delivery(pair, reservation_id=old, delivery_id="transport-1")
        assert await pulses(brain, pair) == 0
        confirmed = await brain.confirm_proactive_delivery(pair, reservation_id=current, delivery_id="transport-1")
        assert confirmed["applied"] and await pulses(brain, pair) == 0


async def test_external_report_and_confirmation_share_receipt_identity(database):
    pair = uuid4().hex
    async with session(database) as brain:
        slot = await brain.claim_proactive_slot(pair)
        with pytest.raises(ValueError):
            await brain.record_external_proactive(pair, delivery_id="receipt")
        result = await brain.record_external_proactive(
            pair, reservation_id=slot["reservation_id"], delivery_id="receipt",
        )
        assert result["applied"] and result["proactive_count_24h"] == 1
        assert (await brain.record_external_proactive(pair, delivery_id="receipt"))["duplicate"]
        assert await pulses(brain, pair) == 0
        # Different receipts can have the very same timestamp in a simulation.
        assert (await reply(brain, pair))["learning_outcome"]["outcome"] == "replied"
        before_second = await pulses(brain, pair)
        await brain.record_external_proactive(pair, delivery_id="second")
        assert await pulses(brain, pair) == before_second
        assert (await reply(brain, pair))["learning_outcome"]["pending_rewards"] == 0
        assert len((await brain.get_learning_status(pair))["recent_outcomes"]) == 2
        before_replay = await pulses(brain, pair)
        for key in ("receipt", "second"):
            contact = await brain.store.get_proactive_contact(pair, delivery_id=key)
            assert contact.outcome == "replied"
        assert (await brain.confirm_proactive_delivery(
            pair, reservation_id=slot["reservation_id"], delivery_id="receipt",
        ))["duplicate"]
        assert await pulses(brain, pair) == before_replay
        assert (await brain.store.get_proactive_schedule(pair)).proactive_count_24h == 2


async def test_legacy_claim_then_report_and_delayed_shared_receipt(database):
    pair, other, soul = uuid4().hex, uuid4().hex, uuid4().hex
    async with session(database) as brain:
        claim = await brain.claim_proactive_slot(pair)
        report = await brain.record_external_proactive(pair)
        assert report["reservation_id"] == claim["reservation_id"] and report["proactive_count_24h"] == 1
        tick = await brain.heartbeat_tick(other, commit_proactive_send=True, affect_scope=soul)
        receipt = dict(reservation_id=tick["reservation_id"], delivery_id="delayed")
        brain.clock.advance(minutes=10)
        assert (await reply(brain, other))["learning_outcome"] is None
        with pytest.raises(ValueError):
            await brain.confirm_proactive_delivery(other, affect_scope=pair, **receipt)
        brain.clock.advance(minutes=10)
        assert (await brain.confirm_proactive_delivery(other, **receipt))["applied"]
        assert (await brain.store.get_proactive_contact(other)).affect_scope == soul
        brain.clock.advance(minutes=1)
        assert (await reply(brain, other))["learning_outcome"]["outcome"] == "replied"


async def test_reply_that_overtakes_the_receipt_is_not_scored_as_ignored(database):
    pair = uuid4().hex
    async with session(database) as brain:
        slot = await brain.claim_proactive_slot(pair)
        # The person answers while the host is still reporting the delivery.
        brain.clock.advance(seconds=10)
        await reply(brain, pair)
        brain.clock.advance(seconds=5)
        await brain.confirm_proactive_delivery(
            pair, reservation_id=slot["reservation_id"], delivery_id="transport-late",
        )
        brain.clock.advance(hours=12)
        assert (await brain.heartbeat_tick(pair))["learning"]["outcome"] is None
        assert (await brain.get_learning_status(pair))["recent_outcomes"] == []
