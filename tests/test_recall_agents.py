"""End-to-end source, time and initiative checks. No application or model calls."""

import asyncio
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation, MemorySource
from kristina_brain.affect_circuit import Stimulus, replay
from kristina_brain.affect_contour import Step
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.recall_agents import Catalog, Link, Original, Reference, Request, consider

demo = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "recall_before_choice.py"))
BASE, THREAD, DUE, SCOPE, START, WORDS = (demo[k] for k in ("BASE", "THREAD", "DUE", "SCOPE", "START", "WORDS"))
experiment, journal, quiet, prepare, reopen = (demo[k] for k in ("experiment", "journal", "quiet", "prepare", "reopen"))


async def setup(brain, links, **kw):
    state = await brain.store.get_expectation_state(SCOPE) or {}
    common = dict(thread=THREAD, at=DUE, revision=state.get("rev", 0))
    return (
        Request(request_id="lookup", event_id="morning", **common, **kw),
        Catalog(links=tuple(links), **common),
    )


async def add(brain, book, name, kind="reported", cues=(), **kw):
    event = "in." + name
    now = START + timedelta(minutes=len(book))
    brain.clock.set_utc(now)
    await brain.ingest_message(scope_id=SCOPE, event_id=event, user_input=name, memory_cues=list(cues))
    src = MemorySource(
        source_id=name,
        event_id=event,
        channel="observation",
        observer_id="a",
        author_id="b",
        kind=kind,
        occurred_at=now,
    )
    saved = await brain.record_memory_source(SCOPE, source=src)
    ref = Reference(thread=THREAD, source=src, revision=saved["source"]["revision"], version=1)
    book[name] = Original(ref=ref, text="Private " + name)
    brain.clock.set_utc(DUE)
    return Link(ref=ref, registered=now, episode=name, **kw)


def resolver(book):
    async def read(ref):
        return book.get(ref.source.source_id)

    return read


async def test_history_survives_sleep_restart_and_only_changes_the_private_probe(tmp_path):
    result = await experiment(tmp_path / "test.db")
    assert result["baseline_sources"] == ["line1"]
    assert result["considered"] == (("lab", "a", "morning", "line1"),)
    assert result["without_memory"]["action"] == "none"
    assert result["with_memory"]["intention"] == "ask" and result["with_memory"]["action"] == "message"
    assert result["independent_risk"]["reason"] == "urgent_escalation_hold"


async def test_same_source_different_routes_one_use_no_learning_and_cancellation(tmp_path):
    path = tmp_path / "case.db"
    await prepare(path)
    async with reopen(path) as brain:
        line = journal(path)
        link = Link(ref=line.ref, registered=START, episode="walk", ask_id="ask1")
        read = resolver({"line1": line})
        q, cat = await setup(brain, [link], episode="walk", cues=("route",))
        frame = quiet(threshold=0.8)
        before = await brain.store.get_expectation_state(SCOPE)
        first = await consider(frame, q, cat, read, brain.store)
        second = await consider(frame, q, cat, read, brain.store)
        assert first == second and first.grounds == ("line1",)
        assert await brain.store.get_expectation_state(SCOPE) == before
        assert first.informed.initiative.action == "none"  # custom threshold survives
        assert first.informed.scores["ask"] - first.control.scores["ask"] == pytest.approx(0.04)
        assert len(first.memory.selected) == 1
        item = first.memory.selected[0]
        assert item.candidate.agents == ("short", "long")
        assert item.fragment == WORDS[item.start : item.end] == WORDS
        assert item.candidate.link.ref.source.delivery_id == "receipt1" and WORDS not in repr(first)
        await brain.ingest_message(scope_id=SCOPE, event_id="cancel", user_input="Change of plan")
        await brain.resolve_intention_memory(SCOPE, intention_id="ask1", event_id="cancel", outcome="withdrawn")
        q2, cat2 = await setup(brain, [link])
        cancelled = await consider(frame, q2, cat2, read, brain.store)
        assert cancelled.memory.status == "no_match" and cancelled.control == cancelled.informed
        # The earlier choice remains pinned. Historical words can surface without reviving a plan.
        past = await consider(frame, q2.model_copy(update={"cues": ("route",)}), cat2, read, brain.store)
        assert past.memory.selected and not past.grounds and first.grounds == ("line1",)
        assert (await consider(frame, q, cat, read, brain.store)).memory.status == "stale"


@pytest.mark.parametrize(
    "case,expected",
    [
        ("missing", "missing_original"),
        ("wrong_version", "stale"),
        ("wrong_scope", "stale"),
        ("failure", "error"),
        ("timeout", "timeout"),
        ("chars", "partial"),
        ("concurrent", "stale"),
    ],
)
async def test_resolution_failures_cannot_drive_outreach(tmp_path, case, expected):
    path = tmp_path / "case.db"
    await prepare(path)
    async with reopen(path) as brain:
        line = journal(path)
        link = Link(ref=line.ref, registered=START, episode="walk", ask_id="ask1")
        q, catalog = await setup(
            brain, [link], timeout_ms=10 if case == "timeout" else 1000, chars=1 if case == "chars" else 4096
        )

        async def read(ref):
            if case == "timeout":
                await asyncio.sleep(1)
            if case == "failure":
                raise RuntimeError(WORDS)
            if case == "missing":
                return None
            if case == "wrong_scope":
                other = THREAD.model_copy(update={"scope": "unrelated"})
                return Original(ref=ref.model_copy(update={"thread": other}), text=WORDS)
            if case == "wrong_version":
                return Original(ref=ref.model_copy(update={"version": 2}), text=WORDS)
            if case == "concurrent":
                await brain.interpret_memory(
                    SCOPE,
                    interpretation=MemoryInterpretation(
                        source_id="line1",
                        source_revision=ref.revision,
                        interpretation_id="change",
                        zone="emotional",
                        meaning_id="curious",
                        expected_version=0,
                    ),
                )
            return line

        result = await consider(quiet(), q, catalog, read, brain.store)
        assert result.memory.status == expected and not result.memory.selected
        assert result.informed == result.control and not result.grounds and WORDS not in repr(result)


async def test_source_types_correction_and_attention_budgets(tmp_path):
    async with reopen(tmp_path / "case.db") as brain:
        book = {}
        report = await add(brain, book, "old", cues=("map",))
        correction = await add(brain, book, "fix", "confirmed", replaces="old")
        dream = await add(brain, book, "image", "dream", ("sky",))
        guess = await add(brain, book, "idea", "hypothesis", ("sky",))
        q, cat = await setup(brain, [report, correction, dream, guess], cues=("map",))
        read = resolver(book)
        result = await consider(quiet(), q, cat, read, brain.store)
        assert [r.candidate.sid for r in result.memory.selected] == ["old", "fix"]
        assert result.memory.selected[0].candidate.link.ref.source.kind == "reported"
        assert result.memory.selected[1].candidate.reason == "counterpart"
        assert not result.grounds
        assert result == await consider(
            quiet(), q, cat.model_copy(update={"links": tuple(reversed(cat.links))}), read, brain.store
        )
        for limit in ("limit", "candidates"):
            partial = await consider(quiet(), q.model_copy(update={limit: 1}), cat, read, brain.store)
            assert partial.memory.status == "partial" and ("fix", "missing_counterpart") in partial.memory.excluded
        images = await consider(quiet(), q.model_copy(update={"cues": ("sky",)}), cat, read, brain.store)
        assert {r.candidate.link.ref.source.kind for r in images.memory.selected} == {"dream", "hypothesis"}
        assert images.informed == images.control


async def test_real_outcome_counterexample_and_instruction_never_train_on_read(tmp_path):
    async with reopen(tmp_path / "case.db") as brain:
        book = {}
        links = [await add(brain, book, "lesson", cues=("walk",), experience="instruction")]
        for i, outcome in enumerate(("occurred", "did_not_occur")):
            origin = await add(brain, book, f"pre{i}", "observed")
            links.append(origin)
            await brain.open_expectation(
                SCOPE, expectation_id=f"p{i}", key="walk", source_event_id=origin.ref.source.event_id
            )
            observation = await add(brain, book, f"post{i}", "confirmed")
            links.append(observation)
            await brain.resolve_expectation(
                SCOPE, expectation_id=f"p{i}", outcome=outcome, outcome_event_id=observation.ref.source.event_id
            )
        before = await brain.expectations(SCOPE)
        q, cat = await setup(brain, links, goal="walk")
        result = await consider(quiet(), q, cat, resolver(book), brain.store)
        assert result.memory.status == "complete"
        assert {r.candidate.sid for r in result.memory.selected} == {"lesson", "post0", "post1"}
        assert {outcome for r in result.memory.selected for _, _, outcome in r.candidate.outcomes} == {
            "occurred",
            "did_not_occur",
        }
        assert all("experience" in r.candidate.agents for r in result.memory.selected)
        few = await consider(quiet(), q.model_copy(update={"limit": 1}), cat, resolver(book), brain.store)
        assert few.memory.status == "partial"
        assert before == await brain.expectations(SCOPE) and result.control == result.informed


async def test_permitted_emotional_spike_retrieves_without_reexposure_or_spread(tmp_path):
    async with reopen(tmp_path / "case.db") as brain:
        book = {}
        links = [
            await add(brain, book, "old", cues=("affect.curiosity", "cafe")),
            await add(brain, book, "table", cues=("cafe", "coffee")),
            await add(brain, book, "distant", cues=("coffee",)),
        ]
        episode = Episode(SCOPE, "morning", DUE, (Assessment("curiosity", 1.0, "a"),))
        frame = replay(
            [Stimulus(Step(episode, 0), "a", "b")],
            scope=SCOPE,
            observer="a",
            recipient="b",
            start=DUE,
            initial=BASE,
            baseline=BASE,
        )[0]
        q, cat = await setup(brain, links)
        assert (await consider(frame, q, cat, resolver(book), brain.store)).memory.status == "no_match"
        q = q.model_copy(update={"permitted_reactions": ("curiosity",)})
        result = await consider(frame, q, cat, resolver(book), brain.store)
        assert [r.candidate.sid for r in result.memory.selected] == ["old", "table"]
        assert result.memory.selected[1].candidate.via == ("cafe",)
        assert result.control == result.informed and not result.grounds
        assert frame.receptors["curiosity"].charge == 0


async def test_temporal_cutoff_does_not_backdate_a_late_correction(tmp_path):
    async with reopen(tmp_path / "time.db") as brain:
        book = {}
        old = await add(brain, book, "statement", cues=("place",))
        later = await add(brain, book, "correction", "confirmed", replaces="statement")
        delayed = later.model_copy(update={"registered": DUE + timedelta(seconds=1)})
        q, cat = await setup(brain, [old, delayed], cues=("place",))
        frozen = await consider(quiet(), q, cat, resolver(book), brain.store)
        assert frozen.memory.indexed == ("statement",)
        assert [item.candidate.sid for item in frozen.memory.selected] == ["statement"]
        brain.clock.set_utc(DUE + timedelta(seconds=1))
        await brain.interpret_memory(
            SCOPE,
            interpretation=MemoryInterpretation(
                source_id="statement",
                source_revision=old.ref.revision,
                interpretation_id="change",
                zone="emotional",
                meaning_id="reconsidered",
                basis_source_id="correction",
                expected_version=0,
            ),
        )
        q2, cat2 = await setup(brain, [old, later], cues=("place",))
        invalid = await consider(quiet(), q2, cat2, resolver(book), brain.store)
        assert invalid.memory.status == "stale" and not invalid.memory.selected
        assert frozen.memory.selected[0].candidate.link.ref.source.kind == "reported"


async def test_unregistered_source_and_different_person_do_not_fall_back_to_a_name(tmp_path):
    async with reopen(tmp_path / "pair.db") as brain:
        book = {}
        link = await add(brain, book, "first", cues=("alex",))
        unknown = link.ref.source.model_copy(update={"source_id": "other"})
        missing = link.model_copy(update={"ref": link.ref.model_copy(update={"source": unknown})})
        q, cat = await setup(brain, [missing], cues=("alex",))
        empty = await consider(quiet(), q, cat, resolver(book), brain.store)
        assert empty.memory.status == "partial" and empty.memory.excluded == (("other", "not_registered"),)
        with pytest.raises(ValueError):
            await consider(
                quiet(),
                q.model_copy(update={"thread": THREAD.model_copy(update={"recipient": "alex2"})}),
                cat,
                resolver(book),
                brain.store,
            )
        with pytest.raises(ValueError):
            await setup(brain, [link, link])


@pytest.mark.parametrize("change", [{"recipient": "c"}, {"relation": "travel-to"}])
async def test_an_application_tag_cannot_retarget_or_rewrite_a_plan(tmp_path, change):
    path = tmp_path / "unrelated.db"
    await prepare(path, **change)
    async with reopen(path) as brain:
        line = journal(path)
        link = Link(ref=line.ref, registered=START, episode="walk", ask_id="ask1")
        q, cat = await setup(brain, [link], cues=("route",))
        result = await consider(quiet(), q, cat, resolver({"line1": line}), brain.store)
        assert result.memory.status == "partial" and result.informed == result.control
        assert ("line1", "incompatible_question") in result.memory.excluded


async def test_a_future_condition_cannot_wake_today_s_question(tmp_path):
    path = tmp_path / "condition.db"
    condition = {"subject": "route", "relation": "status", "value": "open"}
    await prepare(path, requires=[condition])
    async with reopen(path) as brain:
        line = journal(path)
        link = Link(ref=line.ref, registered=START, episode="walk", ask_id="ask1")
        brain.clock.set_utc(DUE + timedelta(hours=1))
        await brain.ingest_message(scope_id=SCOPE, event_id="late", user_input="Open")
        await brain.observe_scene(SCOPE, event_id="late", source="observed", facts=[condition])
        q, cat = await setup(brain, [link])
        result = await consider(quiet(), q, cat, resolver({"line1": line}), brain.store)
        assert ("line1", "unverified_condition") in result.memory.excluded
        assert not result.memory.selected and result.control == result.informed
