"""Exercise decision boundaries through real receipt-backed histories."""
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import deliberation
from kristina_brain.deliberation import preview_choice

DEMO = run_path(str(Path(__file__).parents[1] / "examples" / "choice.py"))
deliver, phone, events = DEMO["deliver"], DEMO["PHONE"], DEMO["EVENTS"]
REQUEST = dict(observer_id="writer", scene_id="phone", actions=phone)


@asynccontextmanager
async def session(path, enabled=True):
    brain = DEMO["engine"](path, enabled)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def test_identical_phone_proposals_before_and_after_formation_conflict_restart_and_withdrawal(tmp_path):
    run = await DEMO["replay"](tmp_path / "phone.db")
    assert [r["recommended"] for r in run["timeline"]] == [None, None, 1, 1, 1, None]
    assert [r["evidence"] for r in run["timeline"]] == [[], [], *[["line1", "line2"]] * 3, []]
    assert run["scenes"] == dict(switch=11, keep=11, abstain=11, defer=2)


async def test_unsupported_denial_and_unrelated_convictions_cannot_reward_control(tmp_path):
    async with session(tmp_path / "revision.db") as brain:
        for i, line in enumerate(events[:2], 1):
            await deliver(brain, i, line.replace("забота оставляет место для выбора", "доверие требует честности"))
        assert (await preview_choice(brain, "demo", **REQUEST)).status == "no_basis"
        await deliver(brain, 3, events[0])
        await deliver(brain, 4, events[1])
        assert (await preview_choice(brain, "demo", **REQUEST)).outcome == "switch"
        negative = DEMO["LESSON"].replace("оставляет", "не оставляет")
        for n, episode in enumerate(("Я заказала ужин за подругу.", "Я выбрала гостиницу за сестру."), 5):
            await deliver(brain, n, episode + negative)
            report = await preview_choice(brain, "demo", **REQUEST)
            assert report.status == "no_basis" and not report.grounds and report.recommended is None
        await deliver(brain, 7, "Я предложила сыну самому выбрать кружок." + DEMO["LESSON"])
        await deliver(brain, 8, "Я выслушала пожелания спутника перед поездкой." + DEMO["LESSON"])
        restored = await preview_choice(brain, "demo", **REQUEST)
        assert [g.statement.source_id for g in restored.grounds] == ["line7", "line8"]
        assert restored.recommended == 1


async def test_recheck_binds_order_scene_memory_scope_observer_and_profile(tmp_path):
    path = tmp_path / "read.db"
    async with session(path) as brain:
        for scope in ("demo", "other"):
            for n, line in enumerate(events[:2], 1):
                await deliver(brain, n, line, scope)
        before = (await brain.store.get_dialogue_state("demo"), await brain.goals("demo"), await brain.expectations("demo"))
        view = await preview_choice(brain, "demo", **REQUEST)
        assert await view.is_current(brain, "demo", **REQUEST)
        assert not await view.is_current(brain, "other", **REQUEST)
        for changed in (dict(scene_id="later"), dict(observer_id="other"), dict(actions=phone[::-1])):
            assert not await view.is_current(brain, "demo", **(REQUEST | changed))
        assert (await preview_choice(brain, "demo", **(REQUEST | dict(observer_id="other")))).status == "no_basis"
        assert before == (await brain.store.get_dialogue_state("demo"), await brain.goals("demo"), await brain.expectations("demo"))
        assert all(line not in repr(view) for line in phone)
    async with session(path, False) as brain:
        assert not await view.is_current(brain, "demo", **REQUEST)
        assert (await preview_choice(brain, "demo", **REQUEST)).status == "disabled"
    async with session(path) as brain:
        await brain.clear_expectations("demo")
        assert not await view.is_current(brain, "demo", **REQUEST)
        assert (await preview_choice(brain, "demo", **REQUEST)).status == "no_basis"


async def test_withdrawal_during_preview_and_truncated_history_suppress_all_evidence(tmp_path, monkeypatch):
    async with session(tmp_path / "race.db") as brain:
        for i, line in enumerate(events[:2], 1):
            await deliver(brain, i, line)
        with monkeypatch.context() as patch:
            patch.setattr("kristina_brain.convictions._LIMIT", 1)
            partial = await preview_choice(brain, "demo", **REQUEST)
            assert partial.status == "incomplete" and not partial.effects and not partial.grounds
        view = await preview_choice(brain, "demo", **REQUEST)
        discover = deliberation.discover_convictions

        async def withdraw_after_read(*args, **kwargs):
            report = await discover(*args, **kwargs)
            await deliver(brain, 3, events[3])
            return report

        monkeypatch.setattr(deliberation, "discover_convictions", withdraw_after_read)
        stale = await preview_choice(brain, "demo", **REQUEST)
        assert stale.status == "stale" and stale.recommended is None and not stale.effects and not stale.grounds
        assert not await view.is_current(brain, "demo", **REQUEST)


async def test_no_substitution_for_consent_or_unclear_agency(tmp_path):
    async with session(tmp_path / "consent.db") as brain:
        for i, text in enumerate(events[:2], 1):
            await deliver(brain, i, text)
        uncertain = (
            "Я решу за него, он согласен.", "Я решу за него, получив его согласие.",
            "Я оставлю за собой последнее слово.", "Я спрошу, хочет ли он позвонить, затем заберу телефон.",
            "Я спрошу его мнение и сама решу за него.", "Я решу за него задачу.",
        )
        for actions, outcome in (((phone[0], *uncertain), "defer"), ((*uncertain, phone[1]), "abstain")):
            view = await preview_choice(brain, "demo", **(REQUEST | dict(actions=actions)))
            assert view.outcome == outcome and view.recommended is None
            assert view.effects.count("unknown") == len(uncertain)
        with pytest.raises(ValueError):
            await preview_choice(brain, "demo", **(REQUEST | dict(actions=())))
