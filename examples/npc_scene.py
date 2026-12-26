"""Stoneford Crossing — a complete game scene that drives Brain Core as an NPC engine.

    python examples/npc_scene.py          # scripted night; every claim is checked with assert
    python examples/npc_scene.py --play   # drive the same scene by hand

Three NPCs share one world, one SQLite file and one game clock. The scene owns the map,
the words and every side effect. The core owns mood, attention, learned outcomes and the
choice between acting and staying silent. No LLM is involved: the host classifies each
player action into an explicit appraisal, exactly as a game would from its own input.

What the scene exercises, act by act:

    1. arrival     perception, per-character temperament, scene facts
    2. rooms       delayed outcomes -> a goal from experience -> a world change
    3. namesakes   a rumour stays a lead; two travellers share one name
    4. identity    a confirmed badge, then a correction, gate one action
    5. gate        a second confirmed outcome makes the guard act on his own
    6. night       the game clock silences everyone; a dream and sleep consolidation
    7. dawn        an intention wakes up without any input; warm NPC speaks, hostile one does not
    8. restart     SQLite is reopened; a control scope is erased and the NPC waits again
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal

STORY = "stoneford"
PLAYER = "player-1"  # the traveller's stable entity ID inside scene facts
PLAYER_SCOPE = "player:1"  # the same traveller as the relationship segment of a scope
START = datetime(2026, 6, 21, 19, 0, tzinfo=UTC)  # wall clock only drives decay and cooldowns

# ---------------------------------------------------------------------------- scene facts
# One slot is (subject, relation). Encounters get their own subjects, so a corrected badge
# never rewrites the arrival that was already witnessed.
AT_GATE = {"subject": "arrival-1", "relation": "place", "value": "gate"}
AT_INN = {"subject": "arrival-1", "relation": "place", "value": "inn"}
WHO_CAME = {"subject": "arrival-1", "relation": "actor", "value": PLAYER}
LETTER_AT_INN = {"subject": "visit-1", "relation": "place", "value": "inn"}
LETTER_FOR = {"subject": "visit-1", "relation": "visitor", "value": "guest-17"}
FORD_TOLD = {"subject": "ford-2", "relation": "status", "value": "told"}

# The host's own input classifier. A game knows what the player did; it does not need a model
# to label it. Fields map one to one onto the appraisal an LLM would otherwise return.
PERCEPTION: dict[str, tuple[str, float, str]] = {
    "greet": ("warmth", 0.55, "keep"),
    "gift": ("warmth", 0.80, "open"),
    "ask": ("curiosity", 0.70, "open"),
    "rumour": ("curiosity", 0.45, "keep"),
    "trouble": ("concern", 0.70, "keep"),
    "threaten": ("frustration", 0.85, "resolve"),
    "chore": ("neutral", 0.30, "keep"),
}


def perceive(kind: str, text: str, topic: str) -> Appraisal:
    reaction, intensity, interest = PERCEPTION[kind]
    return Appraisal(
        reaction=reaction,
        intensity=intensity,
        source_quote=text,
        interest_action=interest,
        topic=topic,
        reflection=f"{kind} at {STORY}",
    )


# ---------------------------------------------------------------------------- the world
@dataclass
class World:
    """Everything the game owns: the map, the stock and the consequences of a command."""

    tick: int = 0  # one tick is one game hour
    hour: float = 19.0
    rooms_ready: int = 0
    gate_barred: bool = False
    letter_passed: bool = False
    herbs_dried: bool = False
    player_place: str = "gate"
    # The host's durable action log and event counter. Event IDs must stay unique per scope for
    # the life of the save, so the counter belongs to the save file, never to a process.
    journal: list[str] = field(default_factory=list)
    events: int = 0

    def next_event_id(self, npc_id: str) -> str:
        self.events += 1
        return f"{npc_id}-e{self.events:04d}"

    def execute(self, action: str, command_id: str) -> str:
        """Apply one authorized step. The core never touches this state."""
        if action in ("prepare_room", "barter_linen"):
            self.rooms_ready = min(2, self.rooms_ready + 1)
            detail = "a bed is made up" if action == "prepare_room" else "linen bartered from the mill"
            detail = f"{detail} ({self.rooms_ready} ready)"
        elif action == "bar_gate":
            self.gate_barred = True
            detail = "the gate drops into its brackets"
        elif action == "hand_over_letter":
            self.letter_passed = True
            detail = "the sealed letter changes hands"
        elif action == "dry_herbs":
            self.herbs_dried = True
            detail = "bundles go up into the rafters"
        else:
            raise ValueError(f"no such action in this world: {action}")
        self.journal.append(f"t{self.tick}: {action} [{command_id}] -> {detail}")
        return detail

    def level(self, metric: str) -> int:
        return {
            "rooms_ready": self.rooms_ready,
            "gate_secured": int(self.gate_barred),
            "letter_passed": int(self.letter_passed),
            "herbs_dried": int(self.herbs_dried),
        }[metric]


# ---------------------------------------------------------------------------- the cast
@dataclass(frozen=True)
class Npc:
    npc_id: str
    name: str
    role: str
    place: str
    sheet: dict[str, Any]
    offers: Callable[[World], list[dict[str, Any]]]
    lines: dict[str, str]

    @property
    def scope(self) -> str:
        """One relationship: this character, this story, this player."""
        return f"npc:{self.npc_id}/story:{STORY}/{PLAYER_SCOPE}"

    @property
    def soul(self) -> str:
        """Mood and the slow modes live here, shared by every relationship of this character."""
        return f"soul:{self.npc_id}"


def innkeeper_offers(world: World) -> list[dict[str, Any]]:
    return [
        {
            "metric": "rooms_ready",
            "level": world.level("rooms_ready"),
            "keys": ["asks-1", "asks-2"],  # key i means level i+1 was needed
            "value": 2.0,
            "deadline": 30,
            "actions": [
                {"name": "prepare_room", "cost": 1.0, "limit": 2},
                {"name": "barter_linen", "cost": 1.25, "limit": 1},
            ],
        },
        {
            "metric": "letter_passed",
            "level": world.level("letter_passed"),
            "keys": ["courier-1"],
            "value": 3.0,
            "deadline": 30,
            # Handing over a sealed letter is gated on the live scene: the right visit and
            # the right traveller, not a name that two people share.
            "actions": [
                {"name": "hand_over_letter", "cost": 1.0, "limit": 1, "requires": [LETTER_AT_INN, LETTER_FOR]},
            ],
        },
    ]


def guard_offers(world: World) -> list[dict[str, Any]]:
    return [
        {
            "metric": "gate_secured",
            "level": world.level("gate_secured"),
            "keys": ["trouble-1"],
            "value": 2.0,
            "deadline": 30,
            "actions": [{"name": "bar_gate", "cost": 1.0, "limit": 1}],
        }
    ]


def herbalist_offers(world: World) -> list[dict[str, Any]]:
    return [
        {
            "metric": "herbs_dried",
            "level": world.level("herbs_dried"),
            "keys": ["frost-1"],
            "value": 2.0,
            "deadline": 30,
            "actions": [{"name": "dry_herbs", "cost": 1.0, "limit": 1}],
        }
    ]


NIGHT = [1, 6]  # the game's night, not the server's

CAST: tuple[Npc, ...] = (
    Npc(
        npc_id="mirel",
        name="Mirel",
        role="innkeeper",
        place="inn",
        sheet={
            "template": "game_npc",
            "display_name": "Mirel the innkeeper",
            "clock": "game",
            "night_hours": NIGHT,
            "counterparty_night_hours": NIGHT,
            "memory_neurons": True,
            "traits": {"agreeableness": 0.72, "conscientiousness": 0.88, "neuroticism": 0.30},
        },
        offers=innkeeper_offers,
        lines={
            "ask": "Mirel: \"You were asking about the ford. Sit, I'll tell you while the kettle runs.\"",
            "talk": "Mirel: \"Room's aired out. You look like you walked the long way.\"",
            "share": "Mirel: \"There's stew left. Don't argue.\"",
        },
    ),
    Npc(
        npc_id="bran",
        name="Bran",
        role="gate guard",
        place="gate",
        sheet={
            "template": "game_npc",
            "display_name": "Bran at the gate",
            "clock": "game",
            "night_hours": NIGHT,
            "counterparty_night_hours": NIGHT,
            # memory_neurons stays off: this character gets no automatic recollection.
            "traits": {"agreeableness": 0.28, "neuroticism": 0.55, "conscientiousness": 0.80},
            "proactive_threshold": 0.55,
        },
        offers=guard_offers,
        lines={
            "ask": "Bran: \"Who else is on the road behind you?\"",
            "talk": "Bran: \"Still awake. Don't make that my problem.\"",
            "share": "Bran: \"Gate's barred. That's all you get.\"",
        },
    ),
    Npc(
        npc_id="onyx",
        name="Onyx",
        role="herbalist",
        place="inn",
        sheet={
            "template": "game_npc",
            "display_name": "Onyx the herbalist",
            "clock": "game",
            "night_hours": NIGHT,
            "counterparty_night_hours": NIGHT,
            "memory_neurons": True,
            "traits": {"openness": 0.90, "extraversion": 0.55, "agreeableness": 0.66},
        },
        offers=herbalist_offers,
        lines={
            "ask": "Onyx: \"The river moved. Ask me before you trust that crossing.\"",
            "talk": "Onyx: \"Couldn't sleep either?\"",
            "share": "Onyx: \"I dreamt of the ford. Two stones, and the water over both.\"",
            "plan": "Onyx: \"Before you go — the river moved in the night. Two stones, and the water over both.\"",
        },
    ),
)
BY_ID = {npc.npc_id: npc for npc in CAST}


# ---------------------------------------------------------------------------- the runtime
def say(text: str = "") -> None:
    print(text)


class Scene:
    """The host side of the contract: ingest, observe, plan, execute, report."""

    def __init__(self, brain: BrainEngine, clock: FixedClock, world: World) -> None:
        self.brain = brain
        self.clock = clock
        self.world = world

    async def cast_sheets(self) -> None:
        for npc in CAST:
            await self.brain.set_character(npc.npc_id, npc.sheet)

    async def observe(
        self,
        npc: Npc,
        kind: str,
        text: str,
        *,
        topic: str = "scene",
        facts: Sequence[dict[str, Any]] = (),
        source: str = "observed",
        cues: list[str] | None = None,
        episode_id: str | None = None,
    ) -> str:
        """One inbound event for one NPC, optionally carrying what that NPC can see."""
        event = self.world.next_event_id(npc.npc_id)
        result = await self.brain.ingest_message(
            scope_id=npc.scope,
            event_id=event,
            user_input=text,
            explicit_appraisal=perceive(kind, text, topic),
            affect_scope=npc.soul,
            character_id=npc.npc_id,
            game_hour=self.world.hour,
            memory_cues=cues,
            memory_tick=self.world.tick,
        )
        assert result["event_applied"], f"{npc.npc_id} dropped {event}"
        if facts:
            applied = await self.brain.observe_scene(
                npc.scope,
                event_id=event,
                source=source,
                facts=[dict(f) for f in facts],
                cues=cues,
                episode_id=episode_id,
            )
            assert applied["applied"], f"{npc.npc_id} rejected the batch on {event}"
        return event

    async def promise(self, npc: Npc, expectation_id: str, key: str, text: str) -> None:
        """A forecast recorded before the outcome is known."""
        event = await self.observe(npc, "ask", text, topic=key)
        await self.brain.open_expectation(npc.scope, expectation_id=expectation_id, key=key, source_event_id=event)

    async def outcome(self, npc: Npc, expectation_id: str, *, occurred: bool, text: str) -> None:
        """A later observation closes it. Silence is never a zero: the host must see something."""
        event = await self.observe(npc, "chore" if occurred else "trouble", text)
        await self.brain.resolve_expectation(
            npc.scope,
            expectation_id=expectation_id,
            outcome_event_id=event,
            outcome="occurred" if occurred else "did_not_occur",
        )

    async def plan(self, npc: Npc, *, effect_command_id: str | None = None, note: str = "takes stock") -> dict[str, Any]:
        event = await self.observe(npc, "chore", f"{npc.name} {note}")
        return await self.brain.consider_goals(
            npc.scope,
            event_id=event,
            tick=self.world.tick,
            opportunities=npc.offers(self.world),
            effect_command_id=effect_command_id,
        )

    async def act(self, npc: Npc, goal: dict[str, Any]) -> dict[str, Any]:
        """Claim one step, run it in the world, then acknowledge execution."""
        event = await self.observe(npc, "chore", f"{npc.name} reaches for the work")
        step = await self.brain.claim_goal(
            npc.scope,
            goal_id=goal["goal_id"],
            event_id=event,
            tick=self.world.tick,
            opportunities=npc.offers(self.world),
        )
        command = step.get("command")
        if not (step.get("applied") and command):
            return step
        # The world changes first and the journal is the durable record of that fact.
        detail = self.world.execute(command["action"], command["command_id"])
        say(f"      -> {npc.name} acts: {command['action']} — {detail}")
        await self.settle(npc, command["command_id"])
        return step

    async def settle(self, npc: Npc, command_id: str) -> bool:
        """Acknowledge a step the world already applied. A lost receipt is retried, not dropped."""
        try:
            receipt = await self.observe(npc, "chore", f"{npc.name} finishes")
            await self.brain.record_goal_step(npc.scope, command_id=command_id, event_id=receipt, executed=True)
            return True
        except Exception as exc:  # noqa: BLE001 — the host owns reconciliation, so it must not crash here
            say(f"      (receipt for {command_id} lost: {exc}; reconciled before the next plan)")
            return False

    async def reconcile(self, npc: Npc) -> bool:
        """Close an outstanding claim before planning again, by matching the host's own log.

        Returns True when a step was acknowledged, because the result of that step can only be
        inspected on a later tick.
        """
        goal = (await self.brain.goals(npc.scope))["active"]
        if not goal or goal["phase"] != "claimed":
            return False
        command_id = goal["command"]["command_id"]
        if any(command_id in row for row in self.world.journal):
            return await self.settle(npc, command_id)
        # The world never applied it: report the refusal so another command can be issued.
        declined = await self.observe(npc, "chore", f"{npc.name} lets it go")
        await self.brain.record_goal_step(npc.scope, command_id=command_id, event_id=declined, executed=False)
        say(f"      ({npc.name} never carried out {command_id}; the step is released)")
        return False

    async def pursue(self, npc: Npc, *, max_steps: int = 4, note: str = "takes stock") -> dict[str, Any]:
        """Plan, claim one step, run it, inspect the world again. Repeat while the goal lives."""
        if await self.reconcile(npc):
            self.advance()  # a step just acknowledged can only be inspected on a later tick
        decision = await self.plan(npc, note=note)
        for _ in range(max_steps):
            goal = decision.get("active")
            if goal is None:
                break
            if goal["phase"] == "observing":
                # The step is done; only a fresh look at the world can close the goal.
                say(f"      -> {npc.name} waits for the world to show the result")
                break
            step = await self.act(npc, goal)
            command = step.get("command")
            if not (step.get("applied") and command):
                say(f"      -> {npc.name} holds back: {step.get('reason') or step.get('status')}")
                break
            self.advance()
            decision = await self.plan(npc, effect_command_id=command["command_id"], note="looks at what changed")
        return decision

    async def beat(self, npc: Npc, *, commit: bool = True) -> dict[str, Any]:
        """One heartbeat: speak first, or stay silent and say why."""
        return await self.brain.heartbeat_tick(
            npc.scope,
            affect_scope=npc.soul,
            character_id=npc.npc_id,
            game_hour=self.world.hour,
            commit_proactive_send=commit,
            memory_tick=self.world.tick,
        )

    async def speak(self, npc: Npc, beat: dict[str, Any]) -> str | None:
        """The core decided to reach out and reserved one attempt; the game writes the line."""
        decision = beat["effective_decision"]
        if decision["action"] != "message":
            return None
        line = npc.lines.get(decision["intention"] or "talk", npc.lines["talk"])
        return await self.deliver(npc, line, beat.get("reservation_id"), tag="say")

    async def speak_on_plan(self, npc: Npc) -> str | None:
        """The host decided to speak because the character's own plan came back to mind.

        A reservation is still required, but ``claim_proactive_slot`` deliberately checks only
        the dialogue, the daily limit and the cooldown. Night and distance are the host's to
        check, so the silence of a read-only preview is consulted first.
        """
        preview = await self.brain.preview_proactive(
            npc.scope, game_hour=self.world.hour, affect_scope=npc.soul,
        )
        silence = preview["variants"][0]["silence_reason"]
        if silence:
            say(f"      ({npc.name} holds the plan: {silence})")
            return None
        slot = await self.brain.claim_proactive_slot(npc.scope, intention="plan")
        if not slot["claimed"]:
            say(f"      ({npc.name} keeps the plan to herself: {slot['reason']})")
            return None
        return await self.deliver(npc, npc.lines.get("plan", npc.lines["talk"]), slot["reservation_id"], tag="plan")

    async def answer(self, npc: Npc, line: str, *, tag: str = "reply") -> str | None:
        """A reply to something the player just said. Not outreach, so no attempt is budgeted."""
        reply = await self.brain.record_assistant_reply(
            scope_id=npc.scope, reply_id=f"{npc.npc_id}-{tag}-{self.world.tick}", reply_text=line,
        )
        if not reply["accepted"]:
            say(f"      ({npc.name} says nothing: {reply['reason']})")
            return None
        say(f"      {line}")
        return line

    async def deliver(self, npc: Npc, line: str, reservation: str | None, *, tag: str) -> str | None:
        """A rendered line is this game's transport, so the receipt closes the reservation."""
        reply = await self.brain.record_assistant_reply(
            scope_id=npc.scope,
            reply_id=f"{npc.npc_id}-{tag}-{self.world.tick}",
            reply_text=line,
            is_proactive=True,
        )
        if not reply["accepted"]:
            if reservation:
                await self.brain.cancel_proactive_slot(npc.scope, reservation_id=reservation)
            say(f"      ({npc.name} starts to speak and stops: {reply['reason']}; the attempt is cancelled)")
            return None
        say(f"      {line}")
        if reservation:
            # No affect_scope here: the reservation already carries the one it was taken under,
            # and the two outreach paths take it differently. Passing a guess raises ValueError.
            receipt = await self.brain.confirm_proactive_delivery(
                npc.scope,
                reservation_id=reservation,
                delivery_id=f"line:{npc.npc_id}:{tag}:{self.world.tick}",
            )
            assert receipt["applied"] or receipt.get("duplicate"), receipt
        return line

    def advance(self, hours: int = 1) -> None:
        for _ in range(hours):
            self.world.tick += 1
            self.world.hour = (self.world.hour + 1.0) % 24.0
            self.clock.advance(hours=1)

    async def report(self, npc: Npc) -> str:
        """Read-only inspection. A heartbeat is a working tick, so looking around uses a preview."""
        preview = await self.brain.preview_proactive(
            npc.scope, game_hour=self.world.hour, affect_scope=npc.soul,
        )
        decision = preview["variants"][0]["effective_decision"]
        mood = (await self.brain.emotions.get_emotional_state(npc.soul))["dominant_emotion"]
        attention = ""
        if npc.sheet.get("memory_neurons"):
            recall = await self.brain.recall_memory(npc.scope, tick=self.world.tick)
            attention = f", attention={recall['attention']['mode']}"
        return (
            f"{npc.name:<6} mood={mood:<10} "
            f"decision={decision['action']}/{decision['reason']} score={decision['score']:.2f}{attention}"
        )


@asynccontextmanager
async def session(path: Path, clock: FixedClock, world: World) -> AsyncIterator[Scene]:
    brain = BrainEngine(AsyncSQLiteStateStore(path), clock=clock)
    await brain.start()
    scene = Scene(brain, clock, world)
    await scene.cast_sheets()
    try:
        yield scene
    finally:
        await brain.shutdown()


# ---------------------------------------------------------------------------- scripted night
async def act_arrival(scene: Scene) -> None:
    say("[1] Dusk at the gate — hour 19")
    bran, mirel, onyx = BY_ID["bran"], BY_ID["mirel"], BY_ID["onyx"]
    await scene.observe(
        bran, "chore", "A traveller walks out of the rain", facts=[WHO_CAME, AT_GATE], cues=["rain", "road"]
    )
    await scene.observe(bran, "greet", "The traveller nods at the guard")
    await scene.observe(bran, "threaten", "The traveller refuses to peace-bind the blade", topic="blade")
    await scene.promise(bran, "peace-1", "trouble-1", "Bran expects trouble from this one tonight")

    scene.advance()
    scene.world.player_place = "inn"
    for npc in (mirel, onyx):
        await scene.observe(
            npc, "chore", "The traveller ducks into the common room",
            facts=[WHO_CAME, AT_INN], cues=["rain", "common-room"],
        )
    await scene.observe(mirel, "greet", "The traveller greets the innkeeper and shakes off the rain")
    for npc in CAST:
        say(f"      {await scene.report(npc)}")


async def act_rooms(scene: Scene) -> None:
    say("\n[2] A room, then another — the innkeeper learns demand")
    mirel = BY_ID["mirel"]
    await scene.promise(mirel, "demand-1", "asks-1", "The traveller asks whether a room is free")
    await scene.outcome(mirel, "demand-1", occurred=True, text="The room is taken and paid for")
    scene.advance()
    await scene.promise(mirel, "demand-2", "asks-2", "A carter asks for a second room")
    await scene.outcome(mirel, "demand-2", occurred=True, text="The second room is taken as well")

    beliefs = (await scene.brain.expectations(mirel.scope))["beliefs"]
    say(f"      beliefs: asks-1={beliefs['asks-1']['probability']:.2f} asks-2={beliefs['asks-2']['probability']:.2f}")
    decision = await scene.pursue(mirel)
    assert scene.world.rooms_ready >= 1, "the innkeeper never prepared anything"
    say(f"      goal closed as {decision['status']}, rooms ready: {scene.world.rooms_ready}")


async def act_namesakes(scene: Scene) -> None:
    say("\n[3] Two travellers share one name")
    mirel = BY_ID["mirel"]
    await scene.promise(mirel, "pickup-1", "courier-1", "A courier asks whether anything is held for them")
    await scene.outcome(mirel, "pickup-1", occurred=True, text="The courier collected last week's parcel")
    await scene.observe(
        mirel, "rumour", "A carter claims Val is already inside", source="reported",
        facts=[{"subject": "visit-1", "relation": "visitor", "value": "guest-29"}], cues=["name-val"],
    )
    await scene.observe(
        mirel, "chore", "The letter is still behind the bar; two guests answer to Val", source="confirmed",
        facts=[
            LETTER_AT_INN,
            {"subject": "guest-17", "relation": "alias", "value": "name-val"},
            {"subject": "guest-29", "relation": "alias", "value": "name-val"},
        ],
        cues=["name-val", "letter"],
    )
    view = await scene.brain.scene_memory(mirel.scope)
    assert sorted(view["aliases"]["name-val"]) == ["guest-17", "guest-29"], view["aliases"]
    assert any(lead["relation"] == "visitor" for lead in view["leads"]), view["leads"]
    assert "visit-1" not in {f["subject"] for f in view["facts"] if f["relation"] == "visitor"}
    say("      a rumour stays a lead; the name maps to two identities, so nothing is handed over")

    blocked = await scene.pursue(mirel, note="eyes the letter behind the bar")
    assert blocked["active"] is None and blocked["command"] is None, blocked
    say(f"      planner: {blocked['status']}/{blocked['reason']} — the letter stays behind the bar")


async def act_identity(scene: Scene) -> None:
    say("\n[4] A badge, then a correction")
    mirel = BY_ID["mirel"]
    badge = await scene.observe(
        mirel, "chore", "A guest shows a badge and claims the letter", source="confirmed",
        facts=[{"subject": "visit-1", "relation": "visitor", "value": "guest-29"}], cues=["letter"],
    )
    still_blocked = await scene.pursue(mirel, note="compares the badge with the seal")
    assert not scene.world.letter_passed, "the wrong Val walked away with the letter"
    say(f"      wrong Val: {still_blocked['status']}/{still_blocked['reason']}")

    await scene.observe(
        mirel, "chore", "The seal is read again: the letter belongs to the other Val", source="confirmed",
        facts=[{**LETTER_FOR, "replaces": badge}], cues=["letter"],
    )
    decision = await scene.pursue(mirel, note="checks the corrected name")
    assert scene.world.letter_passed, "the letter never reached the confirmed traveller"
    say(f"      corrected: goal closed as {decision['status']}")


async def act_gate(scene: Scene) -> None:
    say("\n[5] The guard acts on his own experience")
    bran = BY_ID["bran"]
    await scene.outcome(bran, "peace-1", occurred=True, text="A brawl breaks out by the well")
    await scene.promise(bran, "peace-2", "trouble-1", "Bran expects more of the same before midnight")
    await scene.outcome(bran, "peace-2", occurred=True, text="Two riders try the gate after dark")
    decision = await scene.pursue(bran, note="looks down the road")
    assert scene.world.gate_barred, "the gate is still open"
    say(f"      goal closed as {decision['status']}; gate barred without anyone ordering it")


async def act_night(scene: Scene) -> int:
    say("\n[6] Night — the game's clock, not the server's")
    onyx = BY_ID["onyx"]
    while not (NIGHT[0] <= scene.world.hour < NIGHT[1]):
        scene.advance()
    say(f"      game hour {scene.world.hour:.0f}, tick {scene.world.tick}")
    for npc in CAST:
        beat = await scene.beat(npc)
        assert beat["effective_decision"]["reason"] == "quiet_hours", (npc.npc_id, beat["effective_decision"])
        say(f"      {npc.name:<6} silent: {beat['silence_reason']}")

    # Frost twice confirms what the herbalist already suspected about the season.
    for i in (1, 2):
        await scene.promise(onyx, f"frost-{i}", "frost-1", "The herbalist checks the sky for frost")
        await scene.outcome(onyx, f"frost-{i}", occurred=True, text="Frost on the water butt before dawn")

    dream = await scene.brain.record_assistant_reply(
        scope_id=onyx.scope, reply_id="onyx-dream-1", reply_text="Two stones, and the water over both.",
        is_proactive=True, pause_hours=4,
    )
    assert dream["accepted"]
    await scene.brain.record_dream(
        onyx.scope, reply_id="onyx-dream-1",
        facts=[{"subject": "ford-2", "relation": "place", "value": "river-bend"}], cues=["ford", "two-stones"],
    )
    await scene.brain.run_sleep_consolidation(onyx.scope, affect_scope=onyx.soul)

    plan_reply = await scene.brain.record_assistant_reply(
        scope_id=onyx.scope, reply_id="onyx-plan-1", reply_text="In the morning I will warn them about the ford.",
    )
    assert plan_reply["accepted"]
    dawn_tick = scene.world.tick + 3
    stored = await scene.brain.remember_intention(
        onyx.scope, reply_id="onyx-plan-1", intention_id="ford", topic="ford", target=FORD_TOLD,
        cues=["ford", "two-stones"], not_before_tick=dawn_tick, requires=[AT_INN],
    )
    assert stored["applied"]
    say(f"      Onyx dreams of the ford and plans to speak at tick {dawn_tick}; nothing is queued or sent")
    return dawn_tick


async def act_dawn(scene: Scene, dawn_tick: int) -> None:
    say("\n[7] Dawn — a plan wakes up without any input")
    onyx, mirel, bran = BY_ID["onyx"], BY_ID["mirel"], BY_ID["bran"]
    while scene.world.tick < dawn_tick or NIGHT[0] <= scene.world.hour < NIGHT[1]:
        scene.advance()
    say(f"      game hour {scene.world.hour:.0f}, tick {scene.world.tick}")

    beat = await scene.beat(onyx)
    memory = beat["memory"]
    assert memory["attention"]["mode"] == "revisit", memory["attention"]
    assert memory["working"][0].get("intention_id") == "ford", memory["working"][0]
    say(f"      Onyx attention={memory['attention']['mode']} first={memory['working'][0]['zone']}"
        f" topic={memory['working'][0].get('topic')}")
    # The recalled plan is why the host would speak here, not an impulse of the engine's own, so
    # the attempt is reserved by the host. The core only reported that the plan is ready.
    assert beat["effective_decision"]["action"] == "none", beat["effective_decision"]
    held = await scene.speak_on_plan(onyx)
    assert held is None, "a plan should not outrank an unanswered line"
    say("      her own night line is still unanswered, so even a ready plan waits for a turn")

    # Preparing the rooms gave Mirel an idea for breakfast. A long pause
    # alone no longer supplies an urge to talk to the traveller.
    if scene.world.rooms_ready:
        await scene.brain.apply_experience(
            scope_id=mirel.soul, reaction="curiosity", reflection="What could I make for our guests?",
        )
    calls: dict[str, dict[str, Any]] = {}
    spoken: dict[str, str | None] = {}
    for npc in (mirel, bran):
        beat = await scene.beat(npc)
        decision = beat["effective_decision"]
        calls[npc.npc_id] = {**decision, "reservation": beat.get("reservation_id")}
        say(f"      {npc.name:<6} decision={decision['action']}/{decision['reason']} score={decision['score']:.2f}")
        spoken[npc.npc_id] = await scene.speak(npc, beat)
    # Same hour and pause, different experiences and work.
    assert calls["mirel"]["action"] == "message", calls["mirel"]
    assert calls["bran"]["action"] == "none" and calls["bran"]["reason"] == "wants_space", calls["bran"]
    # An attempt was budgeted, the line reached the screen, and the receipt closed the reservation.
    assert calls["mirel"]["reservation"] and spoken["mirel"], calls["mirel"]
    assert calls["bran"]["reservation"] is None and spoken["bran"] is None, calls["bran"]

    # Once the traveller speaks, the warning is an answer rather than outreach: no attempt is
    # budgeted for it, and the cooldown an inbound event opens does not apply.
    await scene.observe(onyx, "ask", "The traveller comes down and asks about the crossing", cues=["ford"])
    warning = await scene.answer(onyx, onyx.lines["plan"], tag="ford")
    assert warning, "the recalled plan never reached the player"

    # Only a later observation of the target can close a plan: the traveller repeats it back.
    heard = await scene.observe(
        onyx, "chore", "The traveller repeats the warning back", source="confirmed",
        facts=[FORD_TOLD], cues=["ford"],
    )
    closed = await scene.brain.resolve_intention_memory(onyx.scope, intention_id="ford", event_id=heard, outcome="completed")
    assert closed["applied"], closed
    say("      the intention closes against the fact the traveller's answer confirmed")

    harvest = await scene.pursue(onyx, note="looks at the frost on the butt")
    assert harvest["status"] in ("fulfilled", "satisfied"), harvest
    say(f"      frost twice over -> {harvest['status']}: the herbs come in")


async def act_restart(path: Path, clock: FixedClock, world: World) -> None:
    say("\n[8] Restart — the same SQLite file, then a control erasure")
    async with session(path, clock, world) as scene:
        mirel, bran, onyx = BY_ID["mirel"], BY_ID["bran"], BY_ID["onyx"]
        facts = {(f["subject"], f["relation"]): f["value"] for f in (await scene.brain.scene_memory(mirel.scope))["facts"]}
        assert facts[("visit-1", "visitor")] == "guest-17", facts
        assert facts[("arrival-1", "place")] == "inn", facts
        beliefs = (await scene.brain.expectations(bran.scope))["beliefs"]
        assert beliefs["trouble-1"]["probability"] > 0.5, beliefs
        history = (await scene.brain.goals(mirel.scope))["history"]
        assert history and any(row.get("status") == "fulfilled" for row in history), history
        say(f"      kept: Mirel's letter went to {facts[('visit-1', 'visitor')]}, "
            f"Bran's trouble belief {beliefs['trouble-1']['probability']:.2f}, "
            f"{len(history)} recorded goal transitions")

        await scene.brain.clear_expectations(onyx.scope)
        control = await scene.pursue(onyx, note="checks the sky after the erasure")
        assert control["active"] is None and control["command"] is None, control
        assert not (await scene.brain.scene_memory(onyx.scope))["facts"]
        say(f"      erased: Onyx plans nothing ({control['reason']}) and remembers no facts")


async def replay(path: Path) -> World:
    clock = FixedClock(START)
    world = World()
    async with session(path, clock, world) as scene:
        await act_arrival(scene)
        await act_rooms(scene)
        await act_namesakes(scene)
        await act_identity(scene)
        await act_gate(scene)
        dawn_tick = await act_night(scene)
        await act_dawn(scene, dawn_tick)
    await act_restart(path, clock, world)
    say("\nWorld journal")
    for row in world.journal:
        say(f"      {row}")
    return world


# ---------------------------------------------------------------------------- interactive
# Verbs that address one NPC directly; the rest of the commands carry their own evidence.
ADDRESS = ("greet", "ask", "gift", "threaten")

HELP = """
  look                   the world, and every NPC's mood and current decision
  greet|ask|gift|threaten <npc>   address Mirel, Bran or Onyx
  room                   ask Mirel for a room (a confirmed demand signal)
  trouble                a brawl at the gate (a confirmed outcome for Bran)
  courier                a courier collects a parcel (the evidence behind the letter)
  rumour                 a carter claims Val is already inside (second hand: a lead)
  badge <guest-17|guest-29>       confirm, or correct, who the letter is for
  plan <npc>             run the planner and execute whatever it claims
  wait [hours]           advance the game clock; everyone may speak first
  journal                every world change so far
  help | quit
"""


class Play:
    """Interactive driver: the same scene, one player command at a time."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.n = 0
        self.asks = 0
        self.badge_event: str | None = None

    def _id(self, tag: str) -> str:
        self.n += 1
        return f"{tag}-{self.n:02d}"

    async def run(self, command: str) -> bool:
        parts = command.split()
        if not parts:
            return True
        verb, args = parts[0].lower(), parts[1:]
        scene, world = self.scene, self.scene.world
        if verb in ("quit", "exit"):
            return False
        if verb == "help":
            say(HELP)
        elif verb == "look":
            say(f"      hour {world.hour:.0f} tick {world.tick} | rooms={world.rooms_ready} "
                f"gate={'barred' if world.gate_barred else 'open'} letter={'passed' if world.letter_passed else 'held'}")
            for npc in CAST:
                say(f"      {await scene.report(npc)}")
        elif verb == "journal":
            say("\n".join(f"      {row}" for row in world.journal) or "      nothing has changed yet")
        elif verb in ADDRESS and args:
            npc = BY_ID.get(args[0].lower())
            if npc is None:
                say("      no one here by that name")
            else:
                await scene.observe(npc, verb, f"The traveller: {verb}")
                say(f"      {await scene.report(npc)}")
        elif verb == "room":
            key = self._id("demand")
            # The nth ask in a row is evidence that level n was needed, so it carries the nth key.
            self.asks = min(self.asks + 1, 2)
            await scene.promise(
                BY_ID["mirel"], key, f"asks-{self.asks}", "The traveller asks whether a room is free"
            )
            await scene.outcome(BY_ID["mirel"], key, occurred=True, text="The room is taken and paid for")
            say("      Mirel notes the ask and that it was taken")
        elif verb == "trouble":
            key = self._id("peace")
            await scene.promise(BY_ID["bran"], key, "trouble-1", "Bran expects trouble tonight")
            await scene.outcome(BY_ID["bran"], key, occurred=True, text="A brawl breaks out by the well")
            say("      Bran has one more confirmed night of trouble")
        elif verb == "courier":
            key = self._id("pickup")
            await scene.promise(BY_ID["mirel"], key, "courier-1", "A courier asks whether anything is held for them")
            await scene.outcome(BY_ID["mirel"], key, occurred=True, text="The courier collected the parcel")
            # The same errand puts the sealed letter behind the bar: the action requires that fact.
            await scene.observe(
                BY_ID["mirel"], "chore", "The sealed letter goes behind the bar", source="confirmed",
                facts=[LETTER_AT_INN], cues=["letter"],
            )
            say("      Mirel has seen a courier collect what was left, and the letter is behind the bar")
        elif verb == "rumour":
            await scene.observe(
                BY_ID["mirel"], "rumour", "A carter claims Val is already inside", source="reported",
                facts=[{"subject": "visit-1", "relation": "visitor", "value": "guest-29"}], cues=["name-val"],
            )
            await scene.observe(
                BY_ID["mirel"], "chore", "Two guests answer to Val", source="confirmed",
                facts=[
                    LETTER_AT_INN,
                    {"subject": "guest-17", "relation": "alias", "value": "name-val"},
                    {"subject": "guest-29", "relation": "alias", "value": "name-val"},
                ],
                cues=["name-val", "letter"],
            )
            say("      recorded as a lead; the name now maps to two identities")
        elif verb == "badge" and args:
            guest = args[0]
            if guest not in ("guest-17", "guest-29"):
                say("      a badge names guest-17 or guest-29; nothing is confirmed")
                return True
            fact: dict[str, Any] = {"subject": "visit-1", "relation": "visitor", "value": guest}
            if self.badge_event is not None:
                fact["replaces"] = self.badge_event
            self.badge_event = await scene.observe(
                BY_ID["mirel"], "chore", f"A badge names {guest}", source="confirmed", facts=[fact], cues=["letter"],
            )
            say(f"      the live scene now says the letter is for {guest}")
        elif verb == "plan" and args:
            npc = BY_ID.get(args[0].lower())
            if npc is None:
                say("      no one here by that name")
            else:
                decision = await scene.pursue(npc)
                say(f"      {npc.name}: {decision['status']}/{decision['reason']}")
        elif verb == "wait":
            hours = 1
            if args:
                if not args[0].isdecimal() or not 1 <= int(args[0]) <= 24:
                    say("      wait takes 1 to 24 game hours")
                    return True
                hours = int(args[0])
            for _ in range(hours):
                scene.advance()
                say(f"      -- hour {world.hour:.0f} (tick {world.tick})")
                for npc in CAST:
                    beat = await scene.beat(npc)
                    if await scene.speak(npc, beat) is None:
                        say(f"      {npc.name:<6} stays quiet: {beat['effective_decision']['reason']}")
        else:
            say("      try: help")
        return True


async def play(path: Path) -> None:
    clock = FixedClock(START)
    world = World()
    async with session(path, clock, world) as scene:
        say("Stoneford Crossing. You walk in out of the rain at hour 19.")
        say(HELP)
        await scene.observe(
            BY_ID["bran"], "chore", "A traveller walks out of the rain",
            facts=[WHO_CAME, AT_GATE], cues=["rain", "road"],
        )
        for npc in (BY_ID["mirel"], BY_ID["onyx"]):
            await scene.observe(
                npc, "chore", "The traveller ducks into the common room",
                facts=[WHO_CAME, AT_INN], cues=["rain", "common-room"],
            )
        driver = Play(scene)
        while True:
            try:
                command = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                say()
                break
            if not await driver.run(command):
                break
        say("\nWorld journal")
        for row in world.journal:
            say(f"      {row}")


if __name__ == "__main__":
    interactive = "--play" in sys.argv[1:]
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "stoneford.db"
        asyncio.run(play(db) if interactive else replay(db))
