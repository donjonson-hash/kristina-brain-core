"""The stage 7–12 handoff is explicit. A recorded delivery is not a confirmed act."""

from dataclasses import replace
from pathlib import Path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain.consequences import consequence_cues, preview_consequences
from kristina_brain.decision_bridge import DecisionBridge, bind_alternative
from kristina_brain.forecast_review import review_forecast
from kristina_brain.reflection import Decision, prepare_decision, review_decision
from kristina_brain.value_conflicts import Part, Situation

PAIR = dict(observer_id="writer", partner_id="marcel", context_id="visit")
SCENE = PAIR | dict(scene_id="window")
ACTION = "Я решу за тебя, как поступить."
SITUATION = Situation((Part("promise", (0, -1, 0, 1)), Part("truth", (0, 1, 0, -1))), 1)


@pytest.fixture
async def scene(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from choice import EVENTS, deliver, engine
    from value_conflicts import teach

    brain = engine(tmp_path / "scene.db")
    await brain.start()
    try:
        brain.clock.advance(minutes=12)
        await teach(brain)
        for n, text in enumerate(EVENTS[:2], 9):
            await deliver(brain, n, text)
        view = await preview_consequences(brain, "demo", **SCENE, action=ACTION)
        decision = await prepare_decision(
            brain, "demo", **SCENE, delivery_id="reply", situation=SITUATION, plan=("truth",),
        )
        yield brain, dict(view=view, action=ACTION, selected_index=2, condition_id="ordinary",
                          situation=SITUATION, plan=("truth",), decision=decision)
    finally:
        await brain.shutdown()


async def test_host_can_choose_the_second_branch_without_a_forecast_and_restore_its_identity(scene, tmp_path):
    from choice import engine
    from clarification import observe, send

    brain, args = scene
    decision = args["decision"]
    view = args["view"]
    assert view.alternatives.review.recommended == 1 and view.branches[2].forecast is None
    before = await brain.store.get_expectation_state("demo")
    link = await bind_alternative(brain, "demo", **args)
    assert link.plan == ("truth",) and link.strategy == "return_choice"
    assert link.grounds == ("line10", "line9")
    assert (await bind_alternative(brain, "demo", **args)).alternative_id == link.alternative_id
    assert not await link.is_recorded(brain, "demo", decision)
    assert before == await brain.store.get_expectation_state("demo")
    await send(brain, "reply", "Я не обещаю ждать десять лет.", link.delivery_cues("demo", decision), 11)
    assert (await review_decision(brain, "demo", decision)).status == "unexecuted"
    await observe(brain, "response", "Я понял.", consequence_cues(
        "demo", **PAIR, delivery_id="reply", label="position",
    ), 12, author="marcel")
    saved = link.model_dump_json(), decision.model_dump_json()
    await brain.shutdown()
    restored = engine(tmp_path / "scene.db")
    await restored.start()
    try:
        link = DecisionBridge.model_validate_json(saved[0])
        decision = Decision.model_validate_json(saved[1])
        # A restart with a clock earlier than the delivery must not validate it.
        assert not await link.is_recorded(restored, "demo", decision)
        assert (await review_decision(restored, "demo", decision)).status == "unverified"
        restored.clock.advance(minutes=12)
        assert await link.is_recorded(restored, "demo", decision)
        reviewed = await review_forecast(restored, "demo", **SCENE, delivery_id="reply")
        assert reviewed.status == "ok" and reviewed.strategy == link.strategy
        assert reviewed.prediction is None and reviewed.loss is None
        assert (await review_decision(restored, "demo", decision)).status == "unexecuted"
        await restored.clear_expectations("demo")
        assert not await link.is_recorded(restored, "demo", decision)
    finally:
        await restored.shutdown()


async def test_no_implicit_mapping_for_the_original_a_changed_view_or_an_expired_decision(scene):
    brain, args = scene
    view = args["view"]
    swapped = replace(view.alternatives, proposals=view.alternatives.proposals[::-1])
    for changes in (
        dict(view=None), dict(decision=None), dict(plan=None), dict(plan=("promise",)), dict(selected_index=None),
        dict(selected_index=True), dict(selected_index=0), dict(selected_index=3),
        dict(action="Я решу за тебя, что делать."), dict(view=replace(view, alternatives=swapped)),
        dict(situation=replace(SITUATION, capacity=2)),
        dict(decision=args["decision"].model_copy(update={"context_id": "elsewhere"})),
    ):
        assert await bind_alternative(brain, "demo", **(args | changes)) is None
    assert await bind_alternative(brain, "other", **args) is None
    await brain.ingest_message(scope_id="demo", event_id="later", user_input="Подожди.")
    assert await bind_alternative(brain, "demo", **args) is None


async def test_substitution_or_two_incompatible_cues_on_one_statement_cannot_verify(scene):
    from clarification import send

    brain, args = scene
    decision = args["decision"]
    link = await bind_alternative(brain, "demo", **args)
    assert not link.matches("other", decision)
    for field, value in (("context_id", "other"), ("plan", ("promise",)), ("partner_id", "else")):
        with pytest.raises(ValueError):
            link.delivery_cues("demo", decision.model_copy(update={field: value}))
    for field, value in (("selected_index", 1), ("condition_id", "other"), ("alternative_id", "other")):
        assert not link.model_copy(update={field: value}).matches("demo", decision)
    cues = link.delivery_cues("demo", decision) + ["cf1.t.ask_preference"]
    await send(brain, "reply", "Я не обещаю ждать десять лет.", cues, 11)
    assert not await link.is_recorded(brain, "demo", decision)


async def test_lost_basis_for_the_alternative_invalidates_its_link_only(scene):
    from clarification import send

    brain, args = scene
    decision = args["decision"]
    link = await bind_alternative(brain, "demo", **args)
    await send(brain, "reply", "Выбирай сам.", link.delivery_cues("demo", decision), 11)
    assert await link.is_recorded(brain, "demo", decision)
    source = (await brain.store.get_memory_entry("demo", "line9"))["source"]
    await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
        source_id="line9", source_revision=source["revision"], zone="autobiographical",
        expected_version=1, interpretation_id="withdraw", meaning_id=None,
    ))
    assert not await link.is_recorded(brain, "demo", decision)
    assert (await review_decision(brain, "demo", decision)).status == "unexecuted"
