"""A thought can change without replacing a turn, a value, or an obligation."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.doubt import DoubtEntry, preview_doubt
from kristina_brain.reflection import review_decision


@pytest.fixture
async def recorded(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import marcel_cycle as demo

    path, receipt = tmp_path / "scene.db", tmp_path / "receipt.json"
    await demo.capture(path, receipt)
    d, _, text, quotes = demo.restore(receipt)
    brain = demo.engine(path)
    brain.clock.advance(hours=96)
    await brain.start()
    try:
        yield brain, d, demo, text, quotes
    finally:
        await brain.shutdown()


async def test_principle_can_remain_unsettled_without_changing_a_promise(recorded):
    from marcel_promises import _statement

    brain, d, demo, text, quotes = recorded
    scope = demo.SCOPE
    statement = _statement(text, quotes)

    async def state():
        return (
            await brain.store.get_dialogue_state(scope), await brain.store.get_expectation_state(scope),
            await brain.store.get_homeostasis_state(scope), await brain.store.get_learning_state(scope),
            await brain.store.load_fast_state(scope), await brain.store.load_modes(scope),
            await brain.store.get_proactive_schedule(scope), await brain.store.list_intentions(scope),
            await statement.replay(brain, scope, d.observer_id), await review_decision(brain, scope, d),
        )

    async def view(*journal):
        return await preview_doubt(brain, scope, **demo.PAIR, decision=d, journal=journal)

    before = await state()
    assert before[-2][0] == "ok" and before[-1].status == "unexecuted"
    ready = await view()
    assert ready.status == "available" and not ready.executed and not ready.entries
    edge = ("honesty", "closeness")
    assert ready.without_priority(demo.DILEMMA, edge) == (("promise",), ("truth",))
    with pytest.raises(ValueError):
        ready.without_priority(replace(demo.DILEMMA, capacity=2), edge)
    with pytest.raises(ValueError):
        ready.without_priority(demo.DILEMMA, edge[::-1])

    q = ready.note(note_id="q", focus="principle", principle=edge, text="Какую цену я заплатила за прямоту?")
    opened = await view(q, q)
    assert opened.entries == (q,) and opened.status == "open"
    later = opened.note(note_id="later", focus="choice", text="Я вернусь к этому позже.", stance="set_aside")
    paused = await view(q, later)
    assert paused.status == "set_aside"
    again = paused.note(note_id="again", focus="choice", text="А что было бы иначе?",
                        alternative=("promise",), imagined="Может быть, ему стало бы легче.")
    reopened = await view(q, later, again)
    assert reopened.status == "open"
    kept = reopened.note(note_id="kept", focus="choice", text="Я повторила бы свой ответ.", stance="stand_by")
    assert (await view(q, later, again, kept)).status == "stand_by"
    assert await state() == before


async def test_private_thread_rejects_mixed_authors_gaps_and_future_entries(recorded):
    brain, d, demo, _, _ = recorded

    async def view(*notes, **identity):
        return await preview_doubt(brain, demo.SCOPE, decision=d, journal=notes, **(demo.PAIR | identity))

    ready = await view()
    note = ready.note(note_id="one", focus="choice", text="Сомневаюсь.")
    assert note.text not in repr(note)
    assert DoubtEntry.model_validate_json(note.model_dump_json()) == note
    for field in demo.PAIR:
        bad = await view(note, **{field: "someone_else"})
        assert bad.status == "unverified" and not bad.entries
    with pytest.raises(ValueError):
        ready.note(note_id="absent", focus="choice", text="А другой вариант?", alternative=("other",))
    updated = (await view(note)).note(note_id="two", focus="choice", text="Сегодня я думаю иначе.",
                                       stance="would_change", alternative=("promise",))
    assert (await view(updated)).status == "incomplete"
    assert (await view(note, updated)).status == "would_change"
    conflict = ready.note(note_id="one", focus="choice", text="Другой вопрос.")
    assert (await view(note, conflict)).status == "conflict"
    assert (await view(note.model_copy(update={"text": "Подмена."}))).status == "unverified"
    brain.clock.set_utc(note.at - timedelta(minutes=1))
    assert (await view(note)).status == "unverified"
    brain.clock.advance(hours=1)
    await brain.clear_expectations(demo.SCOPE)
    assert (await view(note)).status == "unverified"
