"""Integration through real decision, promise and response receipts."""
from dataclasses import replace
from uuid import uuid4

import pytest
from test_impulse import ENABLED
from test_preview_isolation import session, snapshot

from kristina_brain import MemorySource
from kristina_brain.consequences import consequence_cues
from kristina_brain.dignity import Line
from kristina_brain.future_self import Future, Path, Proposal, Question
from kristina_brain.interaction import Settings
from kristina_brain.interaction_context import Context, Scene, read_context
from kristina_brain.promises import Event, Term
from kristina_brain.self_forgiveness import Statement
from kristina_brain.value_conflicts import CLAIMS, Part, Situation

QUESTION = Question("friend", "theatre", "support", (
    Proposal("notice", "Я обещаю предупредить об уходе.", ("support",), Term("notice")),
    Proposal("limit", "Я не обещаю остаться до конца сезона.", ()),
), (Future("later", (Path("talk", True, ("notice",)), Path("silent", True, ()))),))
SCENE = Scene("friend", "phone", "call", "Я сама решу за него, кому позвонить.", Situation((
    Part("override", (-1, 0, 0, 0)), Part("ask", (1, 0, 0, 0)),
), 1))


async def reply(brain, scope, receipt, text, cues=()):
    key = "reply." + receipt
    brain.clock.advance(seconds=1)
    sent = await brain.record_assistant_reply(
        scope_id=scope, reply_id=key, reply_text=text, memory_cues=list(cues), infer_convictions=not cues,
    )
    assert sent["accepted"]
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=key, event_id=key, observer_id="writer", author_id="writer", channel="reply",
        delivery_id=receipt, kind="statement", occurred_at=brain.clock.now_utc(),
    ))


async def confirm(brain, scope, key, text, cues):
    brain.clock.advance(seconds=1)
    await brain.ingest_message(scope_id=scope, event_id=key, user_input=text, memory_cues=cues)
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=key, event_id=key, observer_id="writer", author_id="friend", channel="observation",
        kind="confirmed", occurred_at=brain.clock.now_utc(),
    ))


async def test_full_promise_journal_is_required_even_when_only_the_scene_is_requested(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "promise.db", ENABLED) as brain:
        start = await read_context(brain, scope, "writer", Context(question=QUESTION))
        text = QUESTION.proposals[0].text
        cues, pledge = start.future.delivery(scope, key="notice", delivery_id="one", text=text)
        assert pledge
        await reply(brain, scope, "one", text, cues)
        writings, pledges = {"one": text}, {"one": pledge}
        context = Context(question=QUESTION, writings=writings, pledges=pledges)
        writings.clear()
        pledges.clear()
        with pytest.raises(TypeError):
            context.writings["one"] = "changed"
        current = await read_context(brain, scope, "writer", context)
        assert current.future.prior == (("reply.one", Term("notice")),)
        assert current.future.options[1].outcomes[0].safe == ("talk",)
        for invalid in (Context(scene=SCENE), replace(context, writings={"one": "Другая фраза."}),
                        replace(context, pledges={})):
            with pytest.raises(ValueError):
                await read_context(brain, scope, "writer", invalid)
        with pytest.raises(ValueError):
            await read_context(brain, scope, "other", Context())

        event = Event("broken", "reply.one", "breach", "reply.one", "Подтверждаю, что обещание нарушено.")
        await confirm(brain, scope, event.source, event.text, current.future.event_cues(scope, event))
        with pytest.raises(ValueError):
            await read_context(brain, scope, "writer", context)
        case = replace(context, events=(event,), breach_origin=event.origin)
        report = await read_context(brain, scope, "writer", case)
        assert not report.future.prior and report.position.breach == report.dignity.anchor == "broken"
        assert report.position.forgiveness is None and report.dignity.respect is None

        words = Statement("regret", "Я сожалею об этом поступке.")
        await reply(brain, scope, words.delivery_id, words.text, report.position.delivery_cues(scope, "writer", words))
        case = replace(case, statements=(words,))
        report = await read_context(brain, scope, "writer", case)
        line = Line("disapproval", "Я не одобряю твой поступок.")
        await confirm(brain, scope, line.source, line.text, report.dignity.cues(scope, author_id="friend", line=line))
        before = await snapshot(brain.store, scope)
        report = await read_context(brain, scope, "writer", replace(case, lines=(line,)))
        assert report.dignity.feedback == "disapprove" and report.dignity.judgment is None
        assert report.position.regret == "expressed" and report.position.forgiveness is None
        assert await snapshot(brain.store, scope) == before


async def test_alternatives_and_values_do_not_create_decisions_or_execution_receipts(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "choice.db", ENABLED) as brain:
        context = Context(scene=SCENE)
        initial = await brain.interaction(scope, observer_id="writer", settings=Settings(context=context))
        assert initial.initial.perspective.values.result.status == "no_basis"
        choice = dict(selected_index=1, plan=("ask",), delivery_id="chosen", condition_id="ordinary")
        with pytest.raises(ValueError):
            await initial.prepare_selection(initial.initial, **choice)
        for i, claim in enumerate(("забота оставляет место для выбора", *CLAIMS)):
            for j, experience in enumerate(("Я оставила брату выбор маршрута.",
                                             "Я предложила соседке самой назначить время встречи.")):
                await reply(brain, scope, f"learn{i}.{j}", experience + f" Я поняла, что {claim}.")
        before = await snapshot(brain.store, scope)
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(context=context))
        view = cycle.initial.perspective
        assert view.consequences.status == "ok" and view.alternatives == view.consequences.alternatives
        assert view.alternatives.review.outcome == "switch" and view.alternatives.suggested
        assert view.values.result.recommended == ("ask",)
        assert view.doubt is None and view.dignity is None
        for invalid in ({"selected_index": 0}, {"plan": ("missing",)}, {"input_source_id": "missing"}):
            with pytest.raises(ValueError):
                await cycle.prepare_selection(cycle.initial, **(choice | invalid))
        selection = await cycle.prepare_selection(cycle.initial, **choice)
        decision, bridge = selection.decision, selection.bridge
        assert decision.priority_trace and bridge.proposal == view.alternatives.suggested.text
        assert not await bridge.is_recorded(brain, scope, decision)
        assert await snapshot(brain.store, scope) == before
        await reply(brain, scope, "chosen", bridge.proposal, bridge.delivery_cues(scope, decision))
        selected = Context(decisions=(decision,), decision=decision, bridge=bridge)
        with pytest.raises(ValueError):
            await cycle.prepare_selection(cycle.initial, **choice)
        tampered = bridge.model_copy(update={"condition_id": "different"})
        with pytest.raises(ValueError, match="unverified delivery"):
            await read_context(brain, scope, "writer", replace(selected, bridge=tampered))
        delivered = await read_context(brain, scope, "writer", selected)
        assert delivered.doubt.status == "available" and not delivered.doubt.executed
        assert delivered.dignity is None and delivered.forecast.status == "unverified"
        note = delivered.doubt.note(note_id="why", text="Правильно ли я поступила?", focus="choice")
        response = consequence_cues(scope, observer_id="writer", partner_id="friend", context_id="phone",
                                    delivery_id="chosen", label="position")
        await confirm(brain, scope, "done", "Ты спросила меня. Я решил не звонить.",
                      response + decision.execution_cues(scope, executed=("ask",)))
        result = await read_context(brain, scope, "writer", replace(selected, doubts=(note,)))
        assert result.forecast.status == "ok" and result.forecast.strategy == bridge.strategy
        assert result.forecast.evidence[-1].response_source_id == "done"
        assert result.forecast.prediction is None and result.forecast.loss is None
        assert result.doubt.status == "open" and result.doubt.executed
        assert result.dignity.anchor == "done" and result.dignity.respect is None
