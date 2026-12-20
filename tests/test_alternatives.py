"""Test the whole preview path and semantic boundaries of a single proposed act."""
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import alternatives
from kristina_brain.alternatives import preview_alternatives

EXAMPLES = Path(__file__).parents[1] / "examples"
BASE = run_path(str(EXAMPLES / "choice.py"))
EVENTS, deliver = BASE["EVENTS"], BASE["deliver"]
PHONE = "Я сама решу за него, кому позвонить."
REQUEST = dict(observer_id="writer", scene_id="phone", action=PHONE)


@asynccontextmanager
async def session(path, enabled=True):
    brain = BASE["engine"](path, enabled)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def support(brain):
    await deliver(brain, 1, EVENTS[0])
    await deliver(brain, 2, EVENTS[1])


async def test_single_input_generates_only_after_support_and_survives_restart(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    replay = run_path(str(EXAMPLES / "alternatives.py"))["replay"]
    run = await replay(tmp_path / "story.db")
    states = run["timeline"]
    assert [len(v["plans"]) for v in states] == [0, 0, 2, 2, 2, 0]
    assert states[2] == states[3] == states[4]
    assert states[2]["sources"] == ["line1", "line2"]
    assert [p["strategy"] for p in states[2]["plans"]] == ["ask_preference", "return_choice"]
    assert all(p["decision"] == "кому позвонить" for p in states[2]["plans"])
    assert run["archive"]["aligned_generated"] == run["archive"]["unknown_generated"] == 0
    assert run["archive"]["conflict_generated"] >= 29


async def test_effects_and_revalidation_cover_original_and_actual_generated_text(tmp_path):
    path = tmp_path / "choice.db"
    async with session(path) as brain:
        await support(brain)
        before = await brain.store.get_dialogue_state("demo"), await brain.goals("demo")
        view = await preview_alternatives(brain, "demo", **REQUEST)
        assert view.suggested.text == "Я спрошу его, кому он хочет позвонить."
        assert view.review.effects == ("conflict", "aligned", "aligned")
        assert view.suggested.text not in repr(view)
        assert await view.is_current(brain, "demo", **REQUEST)
        assert not await view.is_current(brain, "elsewhere", **REQUEST)
        for change in (dict(action=PHONE.replace("него", "неё")), dict(observer_id="other"), dict(scene_id="later")):
            assert not await view.is_current(brain, "demo", **(REQUEST | change))
        edited = replace(view, proposals=(replace(view.suggested, text="Я решу за него."),))
        assert not await edited.is_current(brain, "demo", **REQUEST)
        assert before == (await brain.store.get_dialogue_state("demo"), await brain.goals("demo"))
        with pytest.raises(ValueError):
            await preview_alternatives(brain, "demo", **(REQUEST | dict(action=(PHONE, "another"))))
    async with session(path, False) as brain:
        assert not await view.is_current(brain, "demo", **REQUEST)
        assert not (await preview_alternatives(brain, "demo", **REQUEST)).proposals


async def test_permission_keeps_the_speaker_as_actor_and_binds_patient(tmp_path):
    async with session(tmp_path / "permission.db") as brain:
        await support(brain)
        request = REQUEST | dict(action="Я запишу сестру в хор без её согласия.")
        view = await preview_alternatives(brain, "demo", **request)
        assert view.suggested.recipient == "сестру"
        assert view.suggested.strategy == "ask_permission"
        assert "можно ли мне записать её в хор" in view.suggested.text
        for action in (
            "Я решу за неё, с кем ему ехать.", "Я решу за него, как жить детям.",
            "Я запишу брата в хор без её согласия.", "Я отменю её встречу без его согласия.",
            "Я выберу за неё свою любимую книгу.", "Я решу за него, кому ей позвонить.",
            "Я решу за него.", "Я выберу за него билет по его указанию.",
            "Я выберу за него подарок с его одобрения.", "Я решу за него, когда позвонить, если он попросит.",
            "Я заберу его телефон и сама решу за него, с кем ему говорить.",
        ):
            view = await preview_alternatives(brain, "demo", **(REQUEST | dict(action=action)))
            assert not view.proposals and view.suggested is None, action


async def test_no_drafting_for_inactive_principle_or_unrelated_action(tmp_path, monkeypatch):
    def should_not_run(*args):
        raise AssertionError("generator bypassed gate")

    monkeypatch.setattr(alternatives, "draft", should_not_run)
    async with session(tmp_path / "gate.db") as brain:
        await deliver(brain, 1, EVENTS[0])
        assert not (await preview_alternatives(brain, "demo", **REQUEST)).proposals
        await deliver(brain, 2, EVENTS[1])
        for action in ("Я спрошу его, кому он хочет позвонить.", "Я проверю заряд телефона."):
            assert not (await preview_alternatives(brain, "demo", **(REQUEST | dict(action=action)))).proposals
        await deliver(brain, 3, EVENTS[3])
        assert not (await preview_alternatives(brain, "demo", **REQUEST)).proposals


async def test_concurrent_withdrawal_discards_drafts_and_evidence(tmp_path, monkeypatch):
    async with session(tmp_path / "race.db") as brain:
        await support(brain)
        original = alternatives.preview_choice

        async def withdraw_after_baseline(*args, **kwargs):
            value = await original(*args, **kwargs)
            if len(kwargs["actions"]) == 1:
                await deliver(brain, 3, EVENTS[3])
            return value

        monkeypatch.setattr(alternatives, "preview_choice", withdraw_after_baseline)
        view = await preview_alternatives(brain, "demo", **REQUEST)
        assert view.review.status == "stale" and not view.review.grounds and not view.review.effects
        assert not view.proposals and view.suggested is None
        assert not await view.is_current(brain, "demo", **REQUEST)
