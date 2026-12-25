"""End-to-end recall against the isolated, network-free lab."""
import json
import sqlite3
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 10, tzinfo=UTC))


def observation(uid, text, reaction="neutral", intensity=0.0, **extras):
    return dict(type="lab_observation", id=uid, text=text, reaction=reaction, intensity=intensity, **extras)


async def tick(core, uid="probe"):
    return await core.process(dict(type="tick", id=uid))


@pytest.mark.parametrize("pending", [True, False])
async def test_open_question_changes_the_selection_but_not_the_record(tmp_path, pending, monkeypatch):
    clock, path = start(), tmp_path / "world.db"
    inputs = [
        observation("a", "Мы открыли окно библиотеки."),
        observation("b", "Мы получили неожиданный подарок от друзей.", "warmth", 0.8),
        observation("c", "Мы получили запечатанное письмо.", "curiosity", 0.7,
                    expectation="lab.opened" if pending else None),
    ]
    idx = 2 if pending else 1
    chosen = inputs[idx]
    sid = "mock." + chosen["id"]
    async with AutonomousCore(path, clock=clock) as core:
        for event in inputs:
            await core.process(event)
        before = await core.memory(sid)
        clock.advance(minutes=59)
        assert (await tick(core, "early"))["synaptic"]["reason"] == "recent_activity"
        clock.advance(minutes=1)
        seen = []
        attend = core._agents.attend

        async def inspect(packet, fast, now):
            await attend(packet, fast, now)
            seen.extend(packet["working"])

        monkeypatch.setattr(core._agents, "attend", inspect)
        row = await tick(core)
        assert row["synaptic"]["selected"]["source_id"] == sid
        assert row["working"] == len(seen) == 1 and not row["sent"]
        assert seen[0]["original"]["text"] == chosen["text"]
        assert seen[0]["origin"]["author_id"] == "mock-experiment"
        assert seen[0]["origin"]["occurred_at"] == before["source"]["occurred_at"]
        assert chosen["text"] not in json.dumps(row, ensure_ascii=False)
        assert (await tick(core))["duplicate"]
    async with AutonomousCore(path, clock=clock) as core:
        clock.advance(hours=2)
        assert (await tick(core, "again"))["synaptic"]["reason"] == "already_considered"
        assert await core.memory(sid) == before
        state = await core._db.get_expectation_state(core._scope)
        assert bool(state.get("pending")) == pending and not state.get("beliefs")
        assert (await core.status())["sources"] == 3


async def test_association_survives_sleep_noise_and_restart(tmp_path):
    path, clock = tmp_path / "long.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        await core.process(observation("old", "В саду выросло дерево.", cues=["garden"]))
        for i in range(25):
            await core.process(observation(f"other{i}", f"Идёт опыт номер {i}."))
        await core.process(observation("now", "Вернулись к беседке.", cues=["garden"]))
        clock.advance(hours=13)
        night = await tick(core, "night")
        assert night["sleep"] and night["synaptic"]["reason"] == "night"
    clock.advance(hours=10)
    async with AutonomousCore(path, clock=clock) as core:
        trace = (await tick(core))["synaptic"]
        assert trace["selected"]["source_id"] == "mock.old"
        assert trace["selected"]["reasons"] == ["association"]


async def test_retrieval_does_not_train_or_hide_the_counterexample(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "trial.db", clock=clock) as core:
        await core.process(dict(type="example", id="win", action="nod", effect="seen"))
        trial = await core.process(dict(type="encounter", id="face", samples=["center"] * 4))
        await core.process(dict(type="feedback", id="loss", command_id=trial["receipt"]["command_id"], effect="not_seen"))
        before = await core.status()
        clock.advance(hours=1)
        row = await tick(core)
        assert set(row["synaptic"]["working_sources"]) == {"mock.win.result", "mock.loss.effect"}
        assert row["synaptic"]["selected"]["agents"] == ["experience"]
        assert row["working"] == 2 and not row["sent"]
        assert (await core.status())["beliefs"] == before["beliefs"]


async def test_missing_original_is_not_a_memory_and_can_retry(tmp_path, monkeypatch):
    clock = start()
    async with AutonomousCore(tmp_path / "missing.db", clock=clock) as core:
        await core.process(observation("a", "В море появился парус.", expectation="lab.sail"))
        clock.advance(hours=1)

        async def missing(source):
            return None

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "resolve_original", missing)
            row = await tick(core, "missing")
            assert row["working"] == 0 and row["synaptic"]["reason"] == "missing_original"
        assert (await tick(core))["working"] == 1


async def test_closed_expectation_is_not_pending_and_weak_signal_can_be_declined(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "closed.db", clock=clock) as core:
        await core.process(observation("first", "Получили письмо.", expectation="lab.opened"))
        await core.process(observation("next", "Открыли конверт.", resolves="lab.opened"))
        clock.advance(hours=1)
        row = await tick(core)
        assert not row["working"] and row["synaptic"]["reason"] == "below_threshold"
        assert all("pending" not in p["reasons"] for p in row["synaptic"]["proposals"])
        with pytest.raises(ValueError):
            await core.process(observation("forged", "Результат.", resolves="effect.c-invalid"))
        assert (await core.status())["sources"] == 2


async def test_atomic_selection_and_world_isolation(tmp_path, monkeypatch):
    clock = start()
    async with AutonomousCore(tmp_path / "one.db", clock=clock) as core:
        await core.process(observation("same", "Рейс задержан.", expectation="lab.flight"))
        clock.advance(hours=1)
        scheduler = Scheduler(core)
        await scheduler.begin(60, "UTC")

        async def fail(*args):
            raise sqlite3.OperationalError("checkpoint failed")

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "log_tick", fail)
            with pytest.raises(sqlite3.OperationalError):
                await scheduler.step()
        assert (await scheduler.step())["synaptic"]["selected"]["source_id"] == "mock.same"
        await scheduler.finish()
    async with AutonomousCore(tmp_path / "two.db", clock=clock) as other:
        await other.process(observation("same", "Снег растаял."))
        clock.advance(hours=1)
        assert (await tick(other))["synaptic"]["reason"] == "no_match"


async def test_bounded_index_retains_pending_source_and_reports_overflow(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "overflow.db", clock=clock) as core:
        await core.process(observation("first", "Ждём поезд.", expectation="lab.train"))
        for i in range(34):
            await core.process(observation(f"noise{i}", f"Измерение {i}.", "warmth", 0.1))
        clock.advance(hours=1)
        row = await tick(core)
        assert row["synaptic"]["status"] == "partial"
        assert row["synaptic"]["index_truncated"]
        assert row["synaptic"]["selected"]["source_id"] == "mock.first"
        assert row["working"] == 1


async def test_changed_snapshot_or_read_error_cannot_consume_selection(tmp_path, monkeypatch):
    clock = start()
    async with AutonomousCore(tmp_path / "stale.db", clock=clock) as core:
        await core.process(observation("a", "Поезд задержан.", expectation="lab.train"))
        clock.advance(hours=1)
        read = core._db.get_expectation_state

        async def changed(scope):
            current = await read(scope)
            return {**current, "rev": current["rev"] + 1}

        async def failed(*args, **kwargs):
            raise sqlite3.OperationalError("simulated index read failure")

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "find_memory_entries", failed)
            assert (await tick(core, "fail"))["synaptic"]["reason"] == "search_error"
        with monkeypatch.context() as patch:
            resolve = core._db.resolve_original

            async def outdated(source):
                original = await resolve(source)
                patch.setattr(core._db, "get_expectation_state", changed)
                return original

            patch.setattr(core._db, "resolve_original", outdated)
            late = await tick(core, "late")
            assert late["working"] == 0 and late["synaptic"]["reason"] == "changed_revision"
        assert (await tick(core))["working"] == 1
