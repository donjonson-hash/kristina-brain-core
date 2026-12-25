"""Paired, private probes on the actual SQLite memory journal."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain.affect_circuit import Risk, Traces, _modulate, _packets, replay
from kristina_brain.affect_contour import Step
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.reappraisal import Mark
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading
from kristina_brain.relationship_plasticity import Rating, compare

demo = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "relationship_plasticity.py"))
session, add, inputs, signal = (demo[k] for k in ("session", "add", "inputs", "signal"))
PAIR, NOW, TOPIC, BASE = (demo[k] for k in ("PAIR", "NOW", "TOPIC", "BASE"))


async def test_matched_histories_change_currents_and_only_cross_a_nearby_threshold():
    table = (await demo["demo"]())["histories"]
    supported, absent, harmed = (table[k] for k in ("support", "no_history", "breach"))
    assert table["repeated_support"]["anxiety"] < supported["anxiety"] < absent["anxiety"] < harmed["anxiety"]
    # The v1 result stays reproducible. In v2 support alone cannot turn down wariness.
    assert supported["signed_control"]["withdrawal"] < absent["withdrawal"] < harmed["signed_control"]["withdrawal"]
    assert supported["withdrawal"] == absent["withdrawal"] < harmed["withdrawal"]
    assert supported["scores"]["be_alone"] < absent["scores"]["be_alone"] < harmed["scores"]["be_alone"]
    assert supported["scores"]["share"] > absent["scores"]["share"] > harmed["scores"]["share"]
    assert {row["proposal"] for row in table.values()} == {"none"}
    assert supported["threshold_probe"]["initiative"] == "message"
    assert harmed["threshold_probe"]["initiative"] == "none"
    for name in ("both", "reversed", "simultaneous"):
        mixed = table[name]
        assert mixed["signed_control"]["weights"] == absent["weights"] and len(mixed["sources"]) == 2
        assert mixed["weights"] != absent["weights"]
        assert min(mixed["traces"].values()) > 0
    assert table["reversed"]["anxiety"] < absent["anxiety"] < table["both"]["anxiety"]
    assert table["both"]["threshold_probe"]["initiative"] == "none"
    assert table["reversed"]["threshold_probe"]["initiative"] == "message"
    assert table["alternating"]["traces"] != table["late_breach"]["traces"]
    assert table["simultaneous"]["anxiety"] == absent["anxiety"]
    assert table["simultaneous"]["withdrawal"] > absent["withdrawal"]


async def test_rereading_never_becomes_training_and_prior_risk_is_preserved(tmp_path):
    async with session(tmp_path / "pair.db") as (engine, clock):
        rows = [await add(engine, clock, i, score) for i, score in enumerate([9, 9, 1])]
        args = await inputs(engine, rows)
        ledger = [
            replace(
                signal(),
                step=Step(
                    Episode(
                        "story", "earlier", NOW - timedelta(minutes=2), (Assessment("warmth", 0.8, "a", focus="b"),)
                    ),
                    0,
                ),
                risk=Risk("observed", 0.9),
            ),
            signal(),
        ]
        args["start"] = NOW - timedelta(minutes=2)
        state = await engine.store.get_expectation_state(PAIR.scope)
        first = await compare(engine, ledger, **args)
        replayed = await compare(engine, ledger * 2, **{**args, "ratings": args["ratings"][::-1] * 3})
        assert first == replayed and first.profile.sensitivity == pytest.approx(0.16)
        assert first.informed.initiative.reason == first.recall.informed.initiative.reason == "urgent_escalation_hold"
        assert state == await engine.store.get_expectation_state(PAIR.scope)
        assert first.adjusted.receptors == first.control.receptors and first.adjusted.cells == first.control.cells
        assert first.control.without_stimulus == first.adjusted.without_stimulus
        assert {k for k, v in first.control.axes.items() if first.adjusted.axes[k] != v} == {
            "anxiety",
            "withdrawal_147",
        }
        assert (
            first.control
            == replay(
                ledger, scope="story", observer="a", recipient="b", start=args["start"], initial=BASE, baseline=BASE
            )[-1]
        )
        assert first.control.axes["anxiety"].before == first.adjusted.axes["anxiety"].before


@pytest.mark.parametrize("kind", ["reported", "fiction", "dream", "hypothesis", "uncertain", "synthetic"])
async def test_unverified_events_cannot_train_a_link(tmp_path, kind):
    async with session(tmp_path / "case.db") as (engine, clock):
        args = await inputs(engine, [await add(engine, clock, 0, 1, kind=kind)])
        result = await compare(engine, [signal()], **args)
        assert result.profile.sensitivity == 0 and result.control == result.adjusted


async def test_topic_time_focus_and_recipient_do_not_transfer(tmp_path):
    async with session(tmp_path / "scope.db") as (engine, clock):
        row = await add(engine, clock, 0, 9, readiness=0)
        args = await inputs(engine, [row])
        result = await compare(engine, [signal(focus=None)], **args)
        assert result.profile.sensitivity > 0 and result.control == result.adjusted
        other = args["request"].model_copy(update={"goal": "art", "cues": (TOPIC,)})
        different = await compare(engine, [signal()], **{**args, "request": other})
        assert not different.profile.evidence and different.control == different.adjusted
        later = replace(row[2], mark=replace(row[2].mark, known_at=NOW))
        unknown = await compare(engine, [signal()], **{**args, "ratings": [later]})
        assert not unknown.profile.evidence
        swapped = replace(signal(focus=None), recipient="c")
        with pytest.raises(ValueError):
            await compare(engine, [swapped], **args)
        ratings = replace(row[2], mark=replace(row[2].mark, reading=Reading(None, Ratings(readiness=10, bond=10))))
        private = await compare(engine, [signal()], **{**args, "ratings": [ratings]})
        assert not private.profile.evidence and private.control == private.adjusted


async def test_truncating_or_losing_a_counterexample_suppresses_modulation(tmp_path):
    async with session(tmp_path / "case.db") as (engine, clock):
        rows = [await add(engine, clock, i, score) for i, score in enumerate([1, 9])]
        args = await inputs(engine, rows)
        narrow = args["request"].model_copy(update={"limit": 1})
        short = await compare(engine, [signal()], **{**args, "request": narrow})
        assert short.recall.memory.status == "complete" and short.profile.status == "incomplete"
        assert short.control == short.adjusted

        async def partial(ref):
            return None if ref == rows[0][0].ref else await args["read"](ref)

        lost = await compare(engine, [signal()], **{**args, "read": partial})
        assert lost.profile.status == "incomplete" and lost.adjusted == lost.control
        rows[0] = (rows[0][0].model_copy(update={"conflicts": ("s1",)}), *rows[0][1:])
        conflict = await compare(engine, [signal()], **await inputs(engine, rows))
        assert conflict.profile.status == "conflict" and not conflict.profile.evidence


async def test_reappraisal_needs_its_own_basis_and_never_rewrites_the_first_frame(tmp_path):
    async with session(tmp_path / "case.db") as (engine, clock):
        origin = await add(engine, clock, 0, 1)
        first = await compare(engine, [signal()], **await inputs(engine, [origin]))
        basis = await add(engine, clock, 1, 9)
        clock.set_utc(NOW - timedelta(days=1))
        note = MemoryInterpretation(
            source_id="s0",
            source_revision=origin[0].ref.revision,
            interpretation_id="revised",
            zone="emotional",
            meaning_id="revisited",
            expected_version=1,
            basis_source_id="s1",
        )
        await engine.interpret_memory(PAIR.scope, interpretation=note)
        changed = Rating(origin[0].ref, Mark(PAIR.scope, note, clock.now_utc(), Reading(None, Ratings(trust=8)), TOPIC))
        args = await inputs(engine, [origin, basis])
        duplicate = await compare(engine, [signal()], **{**args, "ratings": [*args["ratings"], changed]})
        assert duplicate.profile.status == "conflict"
        incomplete = await compare(engine, [signal()], **{**args, "ratings": [origin[2]]})
        assert incomplete.profile.status == "incomplete"
        args["ratings"] = [origin[2], changed]
        second = await compare(engine, [signal()], **args)
        assert second.profile.sensitivity > 0 and second.profile.evidence[0].basis == "s1"
        assert second.profile.evidence[0].version == 2 and len(second.profile.evidence) == 1
        assert first.profile.sensitivity < 0 and first.profile.evidence[0].version == 1
        await engine.interpret_memory(
            PAIR.scope,
            interpretation=MemoryInterpretation(
                source_id="s0",
                source_revision=origin[0].ref.revision,
                interpretation_id="withdrawn",
                zone="emotional",
                meaning_id=None,
                expected_version=2,
            ),
        )
        stale = await compare(engine, [signal()], **args)
        assert stale.profile.status == "stale"
        refreshed = await inputs(engine, [origin, basis])
        withdrawn = await compare(engine, [signal()], **{**refreshed, "ratings": args["ratings"]})
        assert withdrawn.profile.status == "unrated" and withdrawn.control == withdrawn.adjusted


@pytest.mark.parametrize("strength", [-1.0, 1.0, Traces(1, 1), Traces(1, 0), Traces(0, 1)])
def test_edge_sign_and_six_pulse_headroom(strength):
    from kristina_brain.affect_circuit import _replay

    for label in ("warmth", "wariness"):
        items = [
            replace(signal(), step=Step(Episode("story", f"e{i}", NOW, (Assessment(label, 0.8, "a", focus="b"),)), 0))
            for i in range(6)
        ]
        packets, _ = _packets(items[0])
        for p in packets:
            updated = _modulate(items[0], p, strength)
            assert updated.gain * p.gain > 0 and 0.75 <= updated.gain / p.gain <= 1.25
        state = dict(BASE)
        modes = None
        for item in items:
            frame = _replay(
                [item],
                scope="story",
                observer="a",
                recipient="b",
                start=NOW,
                initial=state,
                baseline=BASE,
                threshold=0.62,
                initial_modes=modes,
                target_event=item.step.episode.event_id,
                sensitivity=strength,
            )[0]
            state = {k: frame.axes[k].after for k in BASE}
            modes = {k: v.after for k, v in frame.axes.items() if k not in BASE}
        for k in ("anxiety", "withdrawal_147"):
            base = (BASE | {"withdrawal_147": 0.2})[k]
            assert 0.2 * base - 1e-12 <= frame.axes[k].after <= 1 - 0.2 * (1 - base) + 1e-12


async def test_mid_join_revision_change_cannot_leave_a_privileged_probe(tmp_path, monkeypatch):
    import kristina_brain.relationship_plasticity as module

    async with session(tmp_path / "change.db") as (engine, clock):
        row = await add(engine, clock, 0, 9)
        args = await inputs(engine, [row])
        original = module.at_time

        async def changed(*a, **kw):
            view = await original(*a, **kw)
            await engine.interpret_memory(
                PAIR.scope,
                interpretation=MemoryInterpretation(
                    source_id="s0",
                    source_revision=row[0].ref.revision,
                    interpretation_id="withdraw",
                    zone="emotional",
                    meaning_id=None,
                    expected_version=1,
                ),
            )
            return view

        monkeypatch.setattr(module, "at_time", changed)
        result = await compare(engine, [signal()], **args)
        assert result.profile.status == "stale" and result.adjusted == result.control
        assert not result.recall.memory.selected and result.informed == result.control.with_stimulus


async def test_incomplete_or_duplicated_versions_do_not_delegate_a_rating(tmp_path):
    async with session(tmp_path / "duplicates.db") as (engine, clock):
        row = await add(engine, clock, 0, 9)
        args = await inputs(engine, [row])
        conflicting = replace(row[2], mark=replace(row[2].mark, reading=Reading(None, Ratings(trust=1))))
        result = await compare(engine, [signal()], **{**args, "ratings": [row[2], conflicting]})
        assert result.profile.status == "conflict" and result.adjusted == result.control
        wrong = replace(row[2], ref=row[2].ref.model_copy(update={"version": 2}))
        stale = await compare(engine, [signal()], **{**args, "ratings": [wrong]})
        assert stale.profile.status == "stale" and stale.adjusted == stale.control


async def test_original_time_beats_identifier_arrival_and_recall_order(tmp_path):
    async with session(tmp_path / "time.db") as (engine, clock):
        # s10 sorts before s2, but occurred later. s2 was registered after s10.
        second = await add(engine, clock, 10, 1)
        first = await add(engine, clock, 20, 9, occurred_at=NOW - timedelta(days=8))
        args = await inputs(engine, [second, first])
        result = await compare(engine, [signal()], **args)
        reverse = await compare(engine, [signal()], **await inputs(engine, [first, second]))
        assert result == reverse
        a, b = result.profile.evidence
        assert a.occurred_at < b.occurred_at and a.known_at > b.known_at
        assert result.profile.traces.negative > result.profile.traces.positive > 0
        rows = [await add(engine, clock, i, score) for i, score in ((2, 9), (11, 1))]
        renamed = await compare(engine, [signal()], **await inputs(engine, rows))
        assert renamed.profile.traces == result.profile.traces
        assert renamed.adjusted.packets == result.adjusted.packets


async def test_simultaneous_opposites_share_the_same_prior_context(tmp_path):
    async with session(tmp_path / "ties.db") as (engine, clock):
        at = NOW - timedelta(days=8)
        left = [await add(engine, clock, i, score, occurred_at=at) for i, score in enumerate((9, 1))]
        right = [await add(engine, clock, i, score, occurred_at=at) for i, score in enumerate((1, 9), 2)]
        one = await compare(engine, [signal()], **await inputs(engine, left))
        two = await compare(engine, [signal()], **await inputs(engine, right))
        assert len(one.profile.timeline) == 1
        assert one.profile.traces == two.profile.traces == Traces(0.8 / 2.8, 0.8 / 2.8)
        assert one.adjusted.packets == two.adjusted.packets != one.control.packets
        a, b = one.adjusted.axes["anxiety"], one.control.axes["anxiety"]
        assert a.positive == a.negative > b.negative and a.after == b.after


async def test_new_weak_support_never_weakens_a_stronger_memory(tmp_path):
    async with session(tmp_path / "growth.db") as (engine, clock):
        rows = [await add(engine, clock, i, score) for i, score in enumerate((10, 6, 5, 1, 9, 5))]
        result = await compare(engine, [signal()], **await inputs(engine, rows))
        a, b, c, d, e, f = (m.traces for m in result.profile.timeline)
        assert b.positive > a.positive and b.negative == a.negative == 0
        assert c == b and e == f
        assert d.positive == c.positive and d.negative > 0
        assert e.negative == d.negative and e.positive > d.positive
        assert result.profile.traces == f


async def test_later_reappraisal_rebuilds_sequence_without_moving_the_original(tmp_path):
    async with session(tmp_path / "reread.db") as (engine, clock):
        first = await add(engine, clock, 0, 1)
        second = await add(engine, clock, 1, 1)
        frozen = await compare(engine, [signal()], **await inputs(engine, [first, second]))
        basis = await add(engine, clock, 2, 5)
        clock.set_utc(NOW - timedelta(days=1))
        note = MemoryInterpretation(
            source_id="s0",
            source_revision=first[0].ref.revision,
            interpretation_id="revised",
            zone="emotional",
            meaning_id="revisited",
            expected_version=1,
            basis_source_id="s2",
        )
        await engine.interpret_memory(PAIR.scope, interpretation=note)
        review = Rating(first[0].ref, Mark(PAIR.scope, note, clock.now_utc(), Reading(None, Ratings(trust=9)), TOPIC))
        args = await inputs(engine, [basis, second, first])
        args["ratings"] = (second[2], review, first[2], review)
        updated = await compare(engine, [signal()], **args)
        assert updated.profile.status == "ready"
        assert [m.events for m in updated.profile.timeline] == [("e0",), ("e1",)]
        a, b = updated.profile.evidence
        assert a.basis == "s2" and a.version == 2 and a.known_at > b.known_at
        assert updated.profile.traces.negative > updated.profile.traces.positive > 0
        assert frozen.profile.traces.positive == 0 and frozen.profile.evidence[0].version == 1
        await engine.interpret_memory(
            PAIR.scope,
            interpretation=MemoryInterpretation(
                source_id="s0",
                source_revision=first[0].ref.revision,
                interpretation_id="withdraw",
                zone="emotional",
                meaning_id=None,
                expected_version=2,
            ),
        )
        fresh = await inputs(engine, [basis, second, first])
        withdrawn = await compare(engine, [signal()], **{**fresh, "ratings": args["ratings"]})
        assert withdrawn.profile.traces == Traces(0, 0.8 / 2.8) and len(withdrawn.profile.timeline) == 1
