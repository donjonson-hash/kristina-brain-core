"""The shipped game scene is part of the contract: it must keep running and keep its claims.

``examples/npc_scene.py`` drives three NPCs through one night. The example asserts the core's
behaviour act by act; these tests check that the whole replay still runs, that the world really
changed, and that two relationships of one character stay separate while their mood does not.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from kristina_brain.appraisal import Appraisal

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "npc_scene.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("npc_scene_example", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scene_module = _load()


async def test_scripted_night_changes_the_world_and_survives_a_restart(tmp_path: Path) -> None:
    world = await scene_module.replay(tmp_path / "stoneford.db")

    assert world.rooms_ready == 2, "the innkeeper stopped short of the demand she observed"
    assert world.gate_barred, "the guard never acted on two confirmed nights of trouble"
    assert world.letter_passed, "the corrected identity never unblocked the handover"
    assert world.herbs_dried, "the herbalist ignored two confirmed frosts"
    # Every world change came from a claimed step, in the order the acts ran.
    actions = [row.split()[1] for row in world.journal]
    assert actions == ["prepare_room", "prepare_room", "hand_over_letter", "bar_gate", "dry_herbs"], world.journal


async def test_no_goal_runs_before_its_evidence(tmp_path: Path) -> None:
    """A fresh outpost: the same scene, the same offers, no confirmed outcomes yet."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    async with scene_module.session(tmp_path / "cold.db", clock, world) as scene:
        for npc in scene_module.CAST:
            decision = await scene.plan(npc)
            assert decision["active"] is None and decision["command"] is None, (npc.npc_id, decision)
            assert decision["reason"] == "no_supported_gain", (npc.npc_id, decision)
        assert not world.journal


async def test_one_character_two_relationships(tmp_path: Path) -> None:
    """Mood is the character's; what she witnessed belongs to the relationship that saw it."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    mirel = scene_module.BY_ID["mirel"]
    other = f"npc:{mirel.npc_id}/story:{scene_module.STORY}/player:2"
    async with scene_module.session(tmp_path / "shared.db", clock, world) as scene:
        await scene.observe(
            mirel, "gift", "The traveller pays for the week up front",
            facts=[scene_module.LETTER_AT_INN], source="confirmed",
        )
        shared = await scene.brain.heartbeat_tick(other, affect_scope=mirel.soul, character_id=mirel.npc_id)
        assert shared["mood"] == (await scene.beat(mirel, commit=False))["mood"], "the soul is one"
        assert not (await scene.brain.scene_memory(other))["facts"], "the second guest inherited a memory"
        before = (await scene.brain.emotions.get_emotional_state(mirel.soul))["state"]["irritation"]

        # A second guest sours the same innkeeper; the mood moves for both relationships at once.
        hostile = Appraisal(
            reaction="frustration", intensity=0.9, source_quote="shouting at the bar",
            interest_action="resolve", topic="brawl", reflection="other guest",
        )
        await scene.brain.ingest_message(
            scope_id=other, event_id="other-e1", user_input="The second guest shouts at the bar",
            explicit_appraisal=hostile, affect_scope=mirel.soul, character_id=mirel.npc_id,
        )
        after = (await scene.brain.emotions.get_emotional_state(mirel.soul))["state"]["irritation"]
        assert after > before, "the first relationship never felt the other guest"
        facts = {(f["subject"], f["relation"]) for f in (await scene.brain.scene_memory(mirel.scope))["facts"]}
        assert ("visit-1", "place") in facts, "the innkeeper forgot what she herself confirmed"


@pytest.mark.parametrize("command", ["look", "journal", "help", "nonsense", "greet bran", "plan onyx"])
async def test_interactive_commands_are_safe(tmp_path: Path, command: str) -> None:
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    async with scene_module.session(tmp_path / f"play-{abs(hash(command))}.db", clock, world) as scene:
        driver = scene_module.Play(scene)
        assert await driver.run(command) is True
        assert await driver.run("quit") is False


async def test_interactive_session_can_reach_the_same_outcomes(tmp_path: Path) -> None:
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    async with scene_module.session(tmp_path / "play.db", clock, world) as scene:
        driver = scene_module.Play(scene)
        for command in ("room", "room", "plan mirel", "trouble", "trouble", "plan bran", "wait 2", "look"):
            assert await driver.run(command) is True
    assert world.rooms_ready == 2 and world.gate_barred, world.journal


async def test_interactive_letter_waits_for_the_right_traveller(tmp_path: Path) -> None:
    """The same hand-over, driven by hand: a name is not evidence, a confirmed badge is."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    async with scene_module.session(tmp_path / "letter.db", clock, world) as scene:
        driver = scene_module.Play(scene)
        for command in ("courier", "rumour", "badge guest-29", "plan mirel"):
            await driver.run(command)
        assert not world.letter_passed, "a namesake with a badge walked off with the letter"
        for command in ("badge guest-17", "plan mirel"):
            await driver.run(command)
        assert world.letter_passed, "the corrected badge still did not unblock the hand-over"
