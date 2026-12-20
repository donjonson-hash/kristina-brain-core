"""The grounds at the time of choice remain distinguishable from the current order."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain.reading_change import _key
from kristina_brain.reflection import Decision, prepare_decision, review_decision


@pytest.fixture
def demo(monkeypatch):
    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    return run_path(str(examples / "priority_revision.py"))


async def setup_priority(brain, demo, mode="REVERSE"):
    await demo["establish"](brain)
    history = tuple([await demo["act"](brain, i) for i in (1, 2)])
    await demo["say"](brain, history, demo[mode], "local", 2910)
    brain.clock.set_utc(demo["START"] + timedelta(minutes=4350))
    view = await demo["read"](brain, history, scene="visit3")
    return dict(**demo["PAIR"], history=history, priority=view, scene_id="visit3", delivery_id="decision3",
                situation=demo["DILEMMA"], plan=("truth",))


async def test_local_choice_survives_restart_and_later_withdrawal(tmp_path, demo):
    path = tmp_path / "change.db"
    brain = demo["engine"](path)
    await brain.start()
    try:
        args = await setup_priority(brain, demo)
        history = args["history"]
        # Receipts already in the journal use the original rf1 representation, without a trace field.
        legacy = history[0].model_dump_json(exclude={"priority_trace"})
        prior = await review_decision(brain, "demo", Decision.model_validate_json(legacy))
        assert prior.status == "ok" and prior.decision_key == _key("demo", legacy)
        choice = await prepare_decision(brain, "demo", **args)
        trace = choice.priority_trace
        assert trace and trace.version == 1 and trace.original == (("closeness", "honesty"),)
        assert trace.statements == (("reverse", "reply.local"),)
        assert trace.priority_sources == ("line10", "line9")
        assert trace.conflict_sources[1] == ("reply.decision2", "act2", "effect2")
        assert choice.priorities == choice.decisive == (("honesty", "closeness"),)
        assert await choice.is_current(brain, "demo", args["situation"])
        await demo["send"](brain, choice.delivery_id, "Я не уверена.", choice.delivery_cues("demo"), 4350)
        brain.clock.advance(minutes=3)
        await demo["observe"](brain, "act3", "Исполнено.", choice.execution_cues("demo", executed=choice.plan),
                              4351, author="marcel", kind="confirmed")
        await demo["observe"](brain, "effect3", "Отдалились.", choice.outcome_cues("demo", effects=(0, 1, 0, -1)),
                              4352, author="marcel")
        await demo["say"](brain, history + (choice,), demo["WITHDRAW"], "withdraw", 4354)
        receipts = [d.model_dump_json() for d in (*history, choice)]
    finally:
        await brain.shutdown()

    brain = demo["engine"](path)
    brain.clock.set_utc(demo["START"] + timedelta(days=36))
    await brain.start()
    try:
        history = tuple(Decision.model_validate_json(s) for s in receipts)
        current = await demo["read"](brain, history)
        assert current.recommended == ("promise",)
        old = history[-1]
        report = await review_decision(brain, "demo", old)
        assert report.status == "ok" and report.tensions == (("honesty", "closeness"),)
        altered = old.model_copy(update={"priorities": current.active})
        assert (await review_decision(brain, "demo", altered)).status == "unverified"
        # A new position does not revoke the earlier observation. Retraction of its evidence does.
        source = (await brain.store.get_memory_entry("demo", "effect1"))["source"]
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id="effect1", source_revision=source["revision"], zone="semantic",
            interpretation_id="withdraw", meaning_id=None, expected_version=1,
        ))
        assert (await review_decision(brain, "demo", old)).status == "unverified"
    finally:
        await brain.shutdown()


async def test_rejected_substitution_and_freedom_to_disagree(tmp_path, demo):
    brain = demo["engine"](tmp_path / "guard.db")
    await brain.start()
    try:
        args = await setup_priority(brain, demo)
        view = args["priority"]
        for update in (
            {"priority": replace(view, active=view.original)}, {"history": args["history"][:1]},
            {"partner_id": "friend"}, {"scene_id": "elsewhere"},
        ):
            with pytest.raises(ValueError):
                await prepare_decision(brain, "demo", **(args | update))
        actual = await prepare_decision(brain, "demo", **(args | {"plan": ("promise",)}))
        assert actual.priorities == view.active and not actual.decisive
        assert await actual.is_current(brain, "demo", demo["DILEMMA"])
        trace = actual.priority_trace.model_copy(update={"statements": ()})
        forged = actual.model_copy(update={"priority_trace": trace})
        assert not await forged.is_current(brain, "demo", demo["DILEMMA"])
        await brain.ingest_message(scope_id="demo", event_id="new", user_input="Секунду.")
        assert not await actual.is_current(brain, "demo", demo["DILEMMA"])
        with pytest.raises(ValueError):
            await prepare_decision(brain, "demo", **args)
    finally:
        await brain.shutdown()


async def test_released_priority_is_not_replaced_by_general_rule(tmp_path, demo):
    brain = demo["engine"](tmp_path / "release.db")
    await brain.start()
    try:
        args = await setup_priority(brain, demo, "RELEASE")
        choice = await prepare_decision(brain, "demo", **args)
        assert choice.priority_trace.original and choice.priorities == choice.decisive == ()
        assert await choice.is_current(brain, "demo", args["situation"])
    finally:
        await brain.shutdown()
