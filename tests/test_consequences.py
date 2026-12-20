"""Outcomes belong only to the delivered arm and its next observed reply."""
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation, MemorySource, consequences
from kristina_brain.consequences import consequence_cues, preview_consequences

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return run_path(str(EXAMPLES / "consequences.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        for i, text in enumerate(demo["EVENTS"][:2], 1):
            await demo["deliver"](brain, i, text)
        yield brain
    finally:
        await brain.shutdown()


async def test_known_outcomes_never_override_a_conviction(tmp_path, demo):
    result = await demo["replay"](tmp_path / "history.db")
    assert all(b["probabilities"] is None for b in result["early"]["branches"])
    assert result["missing"]["preferred"] is None
    assert result["missing"]["branches"][2]["probabilities"] is None
    assert result["before"] == result["after"]
    assert result["after"]["preferred"] == 2
    blocked, ask, leave = result["after"]["branches"]
    assert blocked["probabilities"]["position"] > leave["probabilities"]["position"]
    assert not blocked["eligible"] and leave["eligible"] and ask["eligible"]
    assert leave["probabilities"]["position"] > ask["probabilities"]["position"]
    assert leave["probabilities"]["objection"] < ask["probabilities"]["objection"]
    assert result["withdrawn"]["status"] == "no_basis" and not result["withdrawn"]["branches"]


async def test_read_only_replay_isolated_by_strategy_relationship_context_and_scene(tmp_path, demo):
    async with session(demo, tmp_path / "scope.db") as brain:
        read, exchange = demo["preview"], demo["exchange"]
        request = dict(**demo["PAIR"], action=demo["PLAN"], scene_id="now")
        for i in range(8):
            await exchange(brain, i, "ask_preference", "position")
        before = await brain.store.get_expectation_state("demo")
        dialogue = await brain.store.get_dialogue_state("demo")
        view = await read(brain)
        assert view.branches[1].forecast is not None
        assert view.preferred_index is None
        assert [len(b.evidence) for b in view.branches] == [0, 8, 0]
        for _ in range(20):
            assert await read(brain) == view
        assert before == await brain.store.get_expectation_state("demo")
        assert dialogue == await brain.store.get_dialogue_state("demo")
        for changed in ({"partner_id": "stranger"}, {"context_id": "work"}):
            isolated = await preview_consequences(brain, "demo", **(request | changed))
            assert isolated.status == "ok" and all(not b.evidence for b in isolated.branches)
        assert not await view.is_current(brain, "demo", **(request | {"scene_id": "later"}))
        assert not await view.is_current(brain, "other", **request)
        for i in range(8, 16):
            await exchange(brain, i, "return_choice", "objection")
        latest = await read(brain)
        assert latest.branches[1] == view.branches[1]
        assert latest.preferred_index == 1 and latest.branches[0].forecast is None
        assert not await view.is_current(brain, "demo", **request)
        await brain.ingest_message(scope_id="demo", event_id="unlabelled", user_input="Ситуация изменилась.")
        assert not await latest.is_current(brain, "demo", **request)
        await brain.clear_expectations("demo")
        assert not (await read(brain)).branches


async def test_invalid_pairs_and_relabelled_sources_are_excluded(tmp_path, demo):
    async with session(demo, tmp_path / "pairs.db") as brain:
        read, exchange = demo["preview"], demo["exchange"]
        for i, kwargs in enumerate((
            dict(author="unrelated"), dict(receipt="unknown"), dict(context_id="different"),
            dict(kind="fiction"), dict(kind="reported"), dict(kind="uncertain"),
        )):
            await exchange(brain, i, "ask_preference", "position", **kwargs)
        await exchange(brain, 6, "ask_preference", "objection")
        branch = (await read(brain)).branches[1]
        assert [e.reply_source_id for e in branch.evidence] == ["out6"]
        source = (await brain.store.get_memory_entry("demo", "in6"))["source"]
        duplicate = MemorySource.model_validate({k: source[k] for k in MemorySource.model_fields})
        assert not (await brain.record_memory_source("demo", source=duplicate))["applied"]
        assert (await read(brain)).branches[1] == branch
        for version, meaning in ((1, None), (2, "changed")):
            await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
                source_id="in6", source_revision=source["revision"], zone="semantic", meaning_id=meaning,
                interpretation_id=f"edit{version}", expected_version=version,
            ))
            assert not (await read(brain)).branches[1].evidence


async def test_no_credit_for_silence_or_later_unrelated_turn(tmp_path, demo):
    async with session(demo, tmp_path / "silence.db") as brain:
        args = demo["PAIR"] | dict(delivery_id="pending")
        stamp = demo["START"] + timedelta(minutes=20)
        await brain.record_assistant_reply(
            scope_id="demo", reply_id="plan", reply_text="Решение за тобой.",
            memory_cues=consequence_cues("demo", **args, label="return_choice"),
        )
        await brain.record_memory_source("demo", source=MemorySource(
            source_id="plan", observer_id="writer", author_id="writer", channel="reply", event_id="plan",
            delivery_id="pending", kind="statement", occurred_at=stamp,
        ))
        read = demo["preview"]
        assert all(not b.evidence for b in (await read(brain)).branches)
        await brain.ingest_message(scope_id="demo", event_id="gap", user_input="...")
        await brain.ingest_message(
            scope_id="demo", event_id="late", user_input="Отвечу позже.",
            memory_cues=consequence_cues("demo", **args, label="other"),
        )
        await brain.record_memory_source("demo", source=MemorySource(
            source_id="late", observer_id="writer", author_id="kris", channel="observation", event_id="late",
            kind="observed", occurred_at=stamp + timedelta(minutes=1),
        ))
        assert all(not b.evidence for b in (await read(brain)).branches)


async def test_overflow_and_withdrawal_during_read_fail_closed(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as brain:
        await demo["exchange"](brain, 0, "return_choice", "other")
        with monkeypatch.context() as patch:
            patch.setattr(consequences, "_LIMIT", 1)
            partial = await demo["preview"](brain)
            assert partial.status == "incomplete" and not partial.branches
        baseline = consequences.preview_alternatives

        async def withdraw(*args, **kwargs):
            result = await baseline(*args, **kwargs)
            await demo["deliver"](brain, 3, demo["EVENTS"][3])
            return result

        monkeypatch.setattr(consequences, "preview_alternatives", withdraw)
        stale = await demo["preview"](brain)
        assert stale.status == "stale" and not stale.branches and stale.alternatives is None


def test_prequential_predictions_are_blind_to_future_and_to_unchosen_outcomes(demo):
    stable = demo["backtest"]("stable")["trace"]
    swapped = demo["backtest"]("swap")["trace"]
    assert stable[:150] == swapped[:150]
    assert stable[150]["predictions"] == swapped[150]["predictions"]
    assert any(a["observed"] != b["observed"] for a, b in zip(stable[150:], swapped[150:], strict=True))
    for previous, current in zip(swapped, swapped[1:], strict=False):
        untouched = 2 - previous["chosen"]
        assert previous["predictions"][untouched] == current["predictions"][untouched]
