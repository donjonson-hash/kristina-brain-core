"""Private uncertainty must remain separate from testimony and the next independent choice."""
from pathlib import Path

import pytest

from kristina_brain.doubt import DoubtEntry, preview_doubt
from kristina_brain.reflection import Decision, review_decision


@pytest.fixture
def scenario(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import doubt

    return doubt


async def test_reconsideration_survives_restart_without_rewriting_the_original_choice(scenario, tmp_path):
    path = tmp_path / "trip.db"
    run = await scenario.replay(path)
    assert run["first"]["signal"] == "partial"
    assert run["first"]["unknown"] == ("autonomy", "honesty", "care")
    assert run["restart"] == "open"
    assert run["continuations"] == ["open", "stand_by", "would_change"]
    assert run["without_priority"] == (("leave",), ("stay",))
    assert all(set(item) == {"note_id", "focus", "stance"} for item in run["private"]["entries"])
    assert run["next"]["recommended"] == run["first"]["plan"] == ("stay",)
    assert run["next"]["selected"] == ("leave",) and run["next"]["execution"] == "unexecuted"
    assert run["next"]["priorities"] == (scenario.EDGE,) and not run["next"]["decisive"]

    # A second restart uses just the database and the journal retained by the host.
    receipt, *lines = path.with_suffix(".journal.jsonl").read_text(encoding="utf-8").splitlines()
    decision = Decision.model_validate_json(receipt)
    journal = tuple(DoubtEntry.model_validate_json(line) for line in lines)
    brain = scenario.engine(path)
    scenario.at(brain, 366 * 1440)
    await brain.start()
    try:
        verified = await preview_doubt(brain, scenario.SCOPE, **scenario.PAIR, decision=decision, journal=journal)
        assert verified.status == "would_change" and verified.chosen == ("stay",) and verified.executed
        question, principle, change = verified.entries
        assert question.at < principle.at < change.at
        assert question.drawn_to == change.drawn_to == ("leave",)
        assert principle.drawn_to is None
        assert question.imagined and principle.principle == scenario.EDGE and change.alternative == ("leave",)
        later = Decision.model_validate_json(path.with_suffix(".later.json").read_text(encoding="utf-8"))
        assert later.scene_id != decision.scene_id and later.plan == ("leave",)
        assert (await review_decision(brain, scenario.SCOPE, later)).status == "unexecuted"
        mismatched = await preview_doubt(brain, scenario.SCOPE, **scenario.PAIR, decision=later, journal=journal)
        assert mismatched.status == "unverified" and not mismatched.entries
        old = await review_decision(brain, scenario.SCOPE, decision)
        assert old.sources == ("reply.refusal", "stayed", "contact")
        assert old.observed == (None, None, None, -1)
        # A detention exists in this fixture, separately from the measured loss of contact.
        custody = await brain.store.get_memory_entry(scenario.SCOPE, "custody")
        assert custody["source"]["kind"] == "confirmed" and "custody" not in old.sources
    finally:
        await brain.shutdown()


async def test_even_a_change_of_mind_alone_creates_no_action_or_learning(scenario, tmp_path):
    brain = scenario.engine(tmp_path / "private.db")
    await brain.start()

    async def snapshot():
        store, scope = brain.store, scenario.SCOPE
        return (
            await store.get_dialogue_state(scope), await store.get_expectation_state(scope),
            await store.get_homeostasis_state(scope), await store.get_proactive_schedule(scope),
            await store.load_neural_graph(scope), await store.get_learning_state(scope),
            await store.list_intentions(scope), await review_decision(brain, scope, first),
        )

    try:
        first = await scenario.first_choice(brain)
        before = await snapshot()
        journal = await scenario.questions(brain, first)
        args = dict(**scenario.PAIR, decision=first)
        opened = await preview_doubt(brain, scenario.SCOPE, **args, journal=journal)
        assert opened.status == "open"
        with pytest.raises(ValueError):
            opened.note(note_id="bad", focus="choice", text="Чужой вариант", drawn_to=("unknown",))
        keep = opened.note(note_id="keep", focus="choice", text="Всё же остаюсь.",
                           drawn_to=("leave",), stance="stand_by")
        held = await preview_doubt(brain, scenario.SCOPE, **args, journal=(*journal, keep))
        assert held.status == "stand_by" and held.entries[-1].drawn_to != held.chosen
        next_note = opened.note(
            note_id="today", text="Сегодня я выбрала бы отъезд.", focus="choice",
            stance="would_change", alternative=("leave",),
        )
        revised = await preview_doubt(brain, scenario.SCOPE, **args, journal=(*journal, next_note))
        assert revised.status == "would_change" and revised.chosen == first.plan == ("stay",)
        assert await snapshot() == before
    finally:
        await brain.shutdown()
