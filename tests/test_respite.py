"""A voluntary break closes unsolicited channels but preserves the original relationship."""
import asyncio
import os
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4

import pytest
from test_preview_isolation import NOON, PROFILE, session, snapshot

from kristina_brain import Appraisal, MemorySource
from kristina_brain.imagination import preview_imagination
from kristina_brain.respite import choose_respite, preview_respite


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "respite.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def test_explicit_choice_is_scoped_and_preserves_an_open_expectation(database):
    pair, neighbor = uuid4().hex, uuid4().hex
    profile = replace(PROFILE, daytime_recovery=True, memory_routing=True)
    async with session(database, profile) as brain:
        await brain.ingest_message(scope_id=pair, event_id="first", user_input="Я постараюсь прийти.")
        await brain.record_memory_source(pair, source=MemorySource(
            source_id="arrival", observer_id="writer", author_id="guest", event_id="first",
            channel="observation", kind="reported", occurred_at=NOON,
        ))
        await brain.open_expectation(pair, expectation_id="visit", key="visit", source_event_id="first")
        expected = await brain.expectations(pair)
        assert expected["pending"] and not expected["history"]
        other = await snapshot(brain.store, neighbor)
        before = await snapshot(brain.store, pair)
        view = await preview_respite(brain, pair)
        assert view.enabled and not view.active
        assert await snapshot(brain.store, pair) == before

        chosen = await choose_respite(brain, pair, view, minutes=30)
        assert chosen.active and chosen.until == NOON + timedelta(minutes=30)
        assert chosen.version > view.version and chosen.turn == view.turn
        assert chosen.cognitive == view.cognitive and chosen.pressure == view.pressure
        after = await snapshot(brain.store, pair)
        assert {**after, "energy": before["energy"]} == before

        brain.clock.advance(minutes=5)
        incoming = await brain.ingest_message(scope_id=pair, event_id="second", user_input="Можно спросить?")
        assert incoming["event_applied"]
        current = await preview_respite(brain, pair)
        assert current.turn > chosen.turn
        assert (await brain.expectations(pair)) == expected
        assert (await brain.memory_source(pair, source_id="arrival"))["source"]["kind"] == "reported"
        assert await snapshot(brain.store, neighbor) == other


async def test_restart_preserves_no_contact_until_exact_end_and_no_spent_slot(database):
    pair, other = uuid4().hex, uuid4().hex
    profile = replace(PROFILE, daytime_recovery=True)
    async with session(database, profile) as brain:
        assert (await brain.preview_proactive(pair))["variants"][0]["effective_decision"]["action"] == "message"
        await choose_respite(brain, pair, await preview_respite(brain, pair), minutes=30)

    async with session(database, profile) as brain:
        before = await snapshot(brain.store, pair)
        future = await brain.preview_proactive(pair, variants=[
            {"name": "during"}, {"name": "end", "hours_ahead": 0.5},
        ])
        during, end = future["variants"]
        assert during["silence_reason"] == "self_respite"
        assert during["effective_decision"]["action"] == "none"
        assert end["silence_reason"] != "self_respite" and end["effective_decision"]["action"] == "message"
        assert await snapshot(brain.store, pair) == before
        assert (await brain.preview_proactive(other))["variants"][0]["effective_decision"]["action"] == "message"

        live = await brain.heartbeat_tick(pair, commit_proactive_send=True)
        assert live["silence_reason"] == "self_respite" and live["effective_decision"]["action"] == "none"
        assert "reservation_id" not in live
        brain.clock.advance(seconds=1799)
        assert (await preview_respite(brain, pair)).active
        blocked = await brain.claim_proactive_slot(pair)
        assert not blocked["claimed"] and blocked["reason"] == "self_respite"
        assert await brain.store.get_proactive_contact(pair) is None
        assert (await brain.store.get_proactive_schedule(pair)).proactive_count_24h == 0
        brain.clock.advance(seconds=1)
        assert not (await preview_respite(brain, pair)).active
        assert (await brain.claim_proactive_slot(pair))["claimed"]


async def test_ending_early_cannot_override_the_other_persons_request(database):
    pair = uuid4().hex
    async with session(database, replace(PROFILE, daytime_recovery=True)) as brain:
        await brain.ingest_message(scope_id=pair, event_id="hello", user_input="Давай сделаем паузу.")
        await brain.record_assistant_reply(scope_id=pair, reply_id="pause", reply_text="Хорошо.", pause_hours=3)
        await choose_respite(brain, pair, await preview_respite(brain, pair), minutes=60)
        assert (await brain.preview_proactive(pair))["variants"][0]["silence_reason"] == "user_requested_space"
        assert (await brain.heartbeat_tick(pair, commit_proactive_send=True))["silence_reason"] == "user_requested_space"
        brain.clock.advance(minutes=2)
        resumed = await choose_respite(brain, pair, await preview_respite(brain, pair), minutes=0)
        assert not resumed.active
        assert (await brain.claim_proactive_slot(pair))["reason"] == "user_requested_space"


async def test_opt_in_only_and_reject_out_of_scope_or_superseded_choice(database):
    pair, other = uuid4().hex, uuid4().hex
    async with session(database) as brain:
        before = await snapshot(brain.store, pair)
        disabled = await preview_respite(brain, pair)
        assert not disabled.enabled
        with pytest.raises(ValueError):
            await choose_respite(brain, pair, disabled, minutes=10)
        assert await snapshot(brain.store, pair) == before

    async with session(database, replace(PROFILE, daytime_recovery=True)) as brain:
        before = await snapshot(brain.store, pair)
        view = await preview_respite(brain, pair)
        for invalid in (-1, 61, True, 1.5):
            with pytest.raises(ValueError):
                await choose_respite(brain, pair, view, minutes=invalid)
        with pytest.raises(ValueError):
            await choose_respite(brain, other, view, minutes=5)
        assert await snapshot(brain.store, pair) == before
        await brain.ingest_message(scope_id=pair, event_id="hi", user_input="Привет.")
        with pytest.raises(ValueError):
            await choose_respite(brain, pair, view, minutes=5)
        assert not (await preview_respite(brain, pair)).active


async def test_two_writers_cannot_apply_the_same_offer_twice(database):
    pair = uuid4().hex
    profile = replace(PROFILE, daytime_recovery=True)
    async with session(database, profile) as left, session(database, profile) as right:
        offer = await preview_respite(left, pair)
        results = await asyncio.gather(
            choose_respite(left, pair, offer, minutes=1),
            choose_respite(right, pair, offer, minutes=60),
            return_exceptions=True,
        )
        assert sum(isinstance(item, ValueError) for item in results) == 1
        winner, = [item for item in results if not isinstance(item, BaseException)]
        assert winner.active and winner.version == offer.version + 1
        with pytest.raises(ValueError):
            await choose_respite(left, pair, offer, minutes=30)
        assert (await preview_respite(right, pair)).until == winner.until


async def test_new_work_waits_and_pending_imagination_cannot_be_used_during_a_pause(database):
    scope = uuid4().hex
    async with session(database, replace(PROFILE, daytime_recovery=True, memory_routing=True)) as brain:
        await brain.record_assistant_reply(
            scope_id=scope, reply_id="island", reply_text="Остров.", memory_cues=["theme.sea"],
        )
        await brain.record_memory_source(scope, source=MemorySource(
            source_id="island", observer_id="writer", author_id="writer", event_id="island",
            delivery_id="island", channel="reply", kind="dream", occurred_at=NOON,
        ))
        job = await brain.intentions.schedule(
            scope_id=scope, source_event_id="island", kind="research", topic="maps", ttl_minutes=40,
        )
        old = await preview_imagination(brain, scope, observer_id="writer", seed=4)
        assert old.branches and await old.is_current(brain, scope, observer_id="writer")
        await choose_respite(brain, scope, await preview_respite(brain, scope), minutes=30)
        before = await snapshot(brain.store, scope)
        assert not await old.is_current(brain, scope, observer_id="writer")
        assert (await preview_imagination(brain, scope, observer_id="writer", seed=4)).status == "quiet"
        assert await brain.intentions.claim_next_planned(scope) is None
        assert before == await snapshot(brain.store, scope)
        brain.clock.advance(minutes=30)
        running = await brain.intentions.claim_next_planned(scope)
        assert running.intention_id == job.intention_id and running.status == "running"


async def test_first_tick_reads_recovered_signals_and_a_new_turn_does_not_reset_the_pause(database):
    scope = uuid4().hex
    profile = replace(PROFILE, daytime_recovery=True, homeostasis_in_decisions=True, gaba_outreach_brake=0.55)
    async with session(database, profile) as brain:
        for index in (1, 2):
            await brain.ingest_message(
                scope_id=scope, event_id=f"concern-{index}", user_input="Нет связи.",
                explicit_appraisal=Appraisal("concern", 0.9, "Нет связи.", "keep", "радио", "Проверить позже."),
            )
        start = await preview_respite(brain, scope)
        assert start.pressure > 0
        assert (await brain.heartbeat_tick(scope))["homeostatic_drive"]["hold_reason"] == "gaba_brake"
        await choose_respite(brain, scope, start, minutes=30)
        brain.clock.advance(minutes=15)
        await brain.ingest_message(scope_id=scope, event_id="next", user_input="Алло.")
        midway = await preview_respite(brain, scope)
        assert midway.active and midway.turn > start.turn and 0 < midway.pressure < start.pressure
        brain.clock.advance(minutes=15)
        expected = await preview_respite(brain, scope)
        assert not expected.active and expected.pressure == pytest.approx(start.pressure / 2)
        live = await brain.heartbeat_tick(scope)
        assert live["homeostatic_drive"]["hold_reason"] is None
        assert (await brain.homeostasis.load_state(scope)).pressure == pytest.approx(expected.pressure)


async def test_fatigue_preview_and_first_heartbeat_agree_after_torpor_without_consuming_time(database):
    scope = uuid4().hex
    async with session(database, replace(PROFILE, daytime_recovery=True, homeostasis_in_decisions=True)) as brain:
        state = await brain.homeostasis.load_state(scope)
        state.energy.v_cognitive = 0.03
        await brain.homeostasis.save_state(scope, state)
        assert (await brain.heartbeat_tick(scope))["homeostatic_drive"]["hold_reason"] == "homeostatic_torpor"
        before = await brain.store.get_homeostasis_state(scope)
        brain.clock.advance(hours=6)
        projected = await brain.fatigue_state(scope)
        assert projected["fatigue"]["v_cognitive"] == pytest.approx(0.39)
        preview = (await brain.preview_proactive(scope))["variants"][0]
        assert await brain.store.get_homeostasis_state(scope) == before
        live = await brain.heartbeat_tick(scope)
        assert live["homeostatic_drive"]["hold_reason"] != "homeostatic_torpor"
        assert live["effective_decision"] == preview["effective_decision"]
        assert live["fatigue"] == projected["fatigue"]
