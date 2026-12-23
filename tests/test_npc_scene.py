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
from kristina_brain.expectations import ExpectationConflict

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


async def test_event_ids_keep_growing_across_sessions(tmp_path: Path) -> None:
    """The counter lives in the save file: a second session must not reuse the first one's IDs."""
    db = tmp_path / "ids.db"
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    bran = scene_module.BY_ID["bran"]
    async with scene_module.session(db, clock, world) as scene:
        first = await scene.observe(bran, "chore", "A traveller walks out of the rain", facts=[scene_module.AT_GATE])
    async with scene_module.session(db, clock, world) as scene:
        second = await scene.observe(bran, "greet", "The traveller comes back through the gate")
    assert first != second and world.events == 2


async def test_a_lost_receipt_is_reconciled_from_the_journal(tmp_path: Path) -> None:
    """The world changed but the receipt never landed: the next plan must not be wedged."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    bran = scene_module.BY_ID["bran"]
    async with scene_module.session(tmp_path / "receipt.db", clock, world) as scene:
        driver = scene_module.Play(scene)
        await driver.run("trouble")
        await driver.run("trouble")
        goal = (await scene.plan(bran))["active"]
        assert goal is not None

        event = await scene.observe(bran, "chore", "Bran reaches for the brackets")
        step = await scene.brain.claim_goal(
            bran.scope, goal_id=goal["goal_id"], event_id=event, tick=world.tick,
            opportunities=bran.offers(world),
        )
        command = step["command"]
        world.execute(command["action"], command["command_id"])  # applied, receipt lost
        with pytest.raises(ExpectationConflict):
            await scene.plan(bran)

        closed = await scene.pursue(bran)
        assert world.gate_barred and closed["status"] in ("fulfilled", "satisfied"), closed


async def test_looking_around_runs_no_tick(tmp_path: Path) -> None:
    """`look` is inspection: it must not move the clock, the schedule or the emotional state."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    mirel = scene_module.BY_ID["mirel"]
    async with scene_module.session(tmp_path / "look.db", clock, world) as scene:
        await scene.observe(mirel, "greet", "The traveller greets the innkeeper")
        schedule = await scene.brain.store.get_proactive_schedule(mirel.scope)
        fast = await scene.brain.store.load_fast_state(mirel.soul)
        events = world.events

        assert await scene.report(mirel)
        assert await scene.brain.store.get_proactive_schedule(mirel.scope) == schedule
        assert await scene.brain.store.load_fast_state(mirel.soul) == fast
        assert world.events == events


async def test_the_courier_errand_is_enough_for_the_letter(tmp_path: Path) -> None:
    """The help text promises two commands behind the hand-over; they have to be enough."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    async with scene_module.session(tmp_path / "errand.db", clock, world) as scene:
        driver = scene_module.Play(scene)
        for command in ("courier", "badge guest-17", "plan mirel"):
            await driver.run(command)
        assert world.letter_passed, "courier plus a confirmed badge still did not release the letter"


@pytest.mark.parametrize("command", ["badge bogus", "wait 0", "wait -3", "wait abc", "wait \u00b2", "wait 25"])
async def test_bad_arguments_change_nothing(tmp_path: Path, command: str) -> None:
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    async with scene_module.session(tmp_path / f"bad-{abs(hash(command))}.db", clock, world) as scene:
        driver = scene_module.Play(scene)
        assert await driver.run(command) is True
        assert world.tick == 0 and world.events == 0
        assert not (await scene.brain.scene_memory(scene_module.BY_ID["mirel"].scope))["facts"]


async def test_a_host_decision_delivers_and_closes_its_own_reservation(tmp_path: Path) -> None:
    """The reservation a host takes differs from the heartbeat's: the receipt must still close it."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    onyx = scene_module.BY_ID["onyx"]
    async with scene_module.session(tmp_path / "plan.db", clock, world) as scene:
        await scene.observe(onyx, "greet", "The traveller greets the herbalist")
        scene.advance()  # past the cooldown that an inbound event opens
        assert await scene.speak_on_plan(onyx), "a host decision could not reach the player"
        # The attempt is spent: the same call cannot take a second one in the same window.
        assert await scene.speak_on_plan(onyx) is None


async def test_a_host_decision_respects_the_game_night(tmp_path: Path) -> None:
    """`claim_proactive_slot` checks no clock, so the scene must not speak through the night."""
    clock = scene_module.FixedClock(scene_module.START)
    world = scene_module.World()
    mirel = scene_module.BY_ID["mirel"]
    async with scene_module.session(tmp_path / "night.db", clock, world) as scene:
        await scene.observe(mirel, "greet", "The traveller greets the innkeeper")
        while not (scene_module.NIGHT[0] <= world.hour < scene_module.NIGHT[1]):
            scene.advance()
        beat = await scene.beat(mirel, commit=False)
        assert beat["silence_reason"] == "quiet_hours", beat
        assert await scene.speak_on_plan(mirel) is None, "a plan spoke in the middle of the game's night"
        # The raw core call is unguarded on purpose; the guard belongs to the host.
        slot = await scene.brain.claim_proactive_slot(mirel.scope, intention="plan")
        assert slot["claimed"], slot
        await scene.brain.cancel_proactive_slot(mirel.scope, reservation_id=slot["reservation_id"])
