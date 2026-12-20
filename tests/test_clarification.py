"""End-to-end guards on asking once and using the first real answer only."""
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation, clarification
from kristina_brain.clarification import preview_clarification, question_cues
from kristina_brain.clarification_ru import read_support
from kristina_brain.convictions import discover_convictions
from kristina_brain.forecast_review import review_forecast

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return run_path(str(EXAMPLES / "clarification.py"))


@asynccontextmanager
async def session(demo, path, n=9):
    brain = demo["engine"](path)
    await brain.start()
    try:
        await demo["seed"](brain, n)
        yield brain
    finally:
        await brain.shutdown()


async def test_independent_answers_after_sleep_and_restart(tmp_path, demo):
    result = await demo["replay"](tmp_path)
    assert result["silence"] == "waiting"
    assert len(result["cases"]) == 128
    assert all(not row["draft"] for row in result["cases"] if row["step"] in ("step_back", "hold", "stop"))
    assert all("?" not in (row["draft"] or "") for row in result["cases"])


async def test_uncertainty_alone_is_not_an_invitation(tmp_path, demo):
    async with session(demo, tmp_path / "cold.db", n=1) as brain:
        assert (await demo["trigger"](brain)).status == "skip"
    async with session(demo, tmp_path / "normal.db") as brain:
        for i, options in enumerate((dict(marked=False), dict(observed="position"), dict(text="Хорошо."))):
            view = await demo["trigger"](brain, **options, receipt=f"normal{i}", minute=40 + i * 2)
            assert not view.question


async def test_guard_against_direct_refusal_and_repeat_in_same_scene(tmp_path, demo):
    async with session(demo, tmp_path / "refusal.db") as brain:
        view = await demo["trigger"](brain, "Не спрашивай меня больше.")
        assert view.status == "direct" and view.next_step == "stop" and not view.question
        assert (await demo["trigger"](brain, receipt="retry", minute=43)).status == "skip"
    async with session(demo, tmp_path / "direct.db") as brain:
        view = await demo["trigger"](brain, "Просто выслушай меня.")
        assert not view.question and view.next_step == "listen"


async def test_answer_only_updates_the_live_scene_and_does_not_train_the_original_forecast(tmp_path, demo):
    async with session(demo, tmp_path / "history.db") as brain:
        identity = demo["IDENTITY"]
        question = await demo["trigger"](brain)
        before = await review_forecast(brain, "demo", **identity)
        value = await discover_convictions(brain, "demo", observer_id="writer")
        assert question.status == "ask" and question.question.count("?") == 1
        with pytest.raises(ValueError):
            question_cues("demo", question, delivery_id="clarify", text="Ты ведь обиделся?")
        pending = await demo["ask"](brain, question)
        assert not await question.is_current(brain, "demo", **identity)
        assert pending.status == "waiting" and not pending.question
        assert await pending.is_current(brain, "demo", **identity)
        answer = await demo["answer"](brain, "Давай вместе разберём, кому лучше позвонить.")
        assert answer.next_step == "discuss" and "Решение за тобой" in answer.candidate_reply
        assert answer.sources == ("observed.choice25", "reply.clarify", "answer")
        assert await answer.is_current(brain, "demo", **identity)
        assert not await answer.is_current(brain, "demo", **(identity | dict(scene_id="elsewhere")))
        assert not await answer.is_current(brain, "other", **identity)
        now = await review_forecast(brain, "demo", **identity)
        assert (now.prediction, now.evidence, now.diagnosis) == (before.prediction, before.evidence, before.diagnosis)
        assert value.items == (await discover_convictions(brain, "demo", observer_id="writer")).items
        await brain.ingest_message(scope_id="demo", event_id="later", user_input="Уже другое дело.")
        expired = await preview_clarification(brain, "demo", **identity)
        assert expired.status == "expired" and expired.candidate_reply is None
        assert not await answer.is_current(brain, "demo", **identity)


@pytest.mark.parametrize("wrong", [
    dict(author="someone"), dict(receipt="different"), dict(kind="fiction"), dict(minute=39),
])
async def test_misbound_answer_cannot_supply_a_preference(tmp_path, demo, wrong):
    async with session(demo, tmp_path / "wrong.db") as brain:
        await demo["ask"](brain, await demo["trigger"](brain))
        view = await demo["answer"](brain, "Давай обсудим вместе.", **wrong)
        assert view.status == "unverified" and not (view.question or view.reading or view.candidate_reply)


async def test_withdrawn_observation_or_concurrent_clear_invalidates_draft(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "erase.db") as brain:
        await demo["ask"](brain, await demo["trigger"](brain))
        result = await demo["answer"](brain, "Побудь рядом.")
        assert result.reading == "listen"
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id="answer", source_revision=result.turn, interpretation_id="withdraw",
            zone="semantic", meaning_id=None, expected_version=1,
        ))
        assert not await result.is_current(brain, "demo", **demo["IDENTITY"])
        assert (await preview_clarification(brain, "demo", **demo["IDENTITY"])).status == "unverified"
    async with session(demo, tmp_path / "race.db") as brain:
        await demo["trigger"](brain)
        inspect = clarification._read

        async def reset(*args, **kwargs):
            value = await inspect(*args, **kwargs)
            await brain.clear_expectations("demo")
            return value

        monkeypatch.setattr(clarification, "_read", reset)
        result = await preview_clarification(brain, "demo", **demo["IDENTITY"])
        assert result.status == "stale" and not result.question and not result.sources


def test_no_advice_from_quotes_other_people_or_refusal():
    for text in ("Она сказала «Давай обсудим вместе».", "Выслушай сестру.", "Побудь рядом с мамой.",
                 "Посоветуй подруге хороший фильм.", "Если захочу, давай обсудим вместе.",
                 "Я сам решу или давай обсудим.", "Не надо мне помогать выбирать."):
        assert read_support(text) == "unclear", text
    assert read_support("Я хочу, чтобы ты просто выслушала меня без комментариев.") == "listen"
    assert read_support("Не пиши мне больше.") == "decline"
