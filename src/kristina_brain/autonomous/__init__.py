"""Brain Core Autonomous 0.1. Event-driven, local and limited to a mock world."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from ..appraisal import Appraisal
from ..clock import ClockProvider
from ..engine import BrainEngine
from ..profile import DEFAULT_PROFILE
from ..provenance import MemorySource
from . import affect_value, competition, content, experience, inspection, mock, object_search, retry
from .anticipation import latest_anticipation
from .impulse import advance_interest
from .observations import observe
from .opportunity import seek
from .private_intention import consider_wishes
from .room import VirtualRoom
from .significance import latest_valuation
from .store import Journal
from .synaptic import SynapticAgents

VERSION = "0.1"
PROFILE = replace(
    DEFAULT_PROFILE,
    timezone="UTC",
    adaptive_learning=True,
    memory_neurons=True,
    memory_routing=True,
    memory_coordinator=True,
    memory_reappraisal=True,
    memory_reflection=True,
    memory_revisit=True,
    memory_desire=True,
    memory_priority=True,
    memory_criteria=True,
    memory_pause=True,
    memory_timing=True,
    memory_habit=True,
    memory_preference=True,
    memory_values=True,
)
Row = dict[str, Any]


class AutonomousCore:
    """One instance per mock world. No transport capable of external side effects."""

    def __init__(self, path: Path, *, clock: ClockProvider | None = None, room: VirtualRoom | None = None):
        self.room = room
        self._db = Journal(path)
        self._agents = SynapticAgents(self._db)
        self._brain = BrainEngine(self._db, profile=PROFILE, clock=clock, llm=None)

    async def __aenter__(self) -> Self:
        try:
            await self._brain.start()
            self._scope = self._db.scope
            self._apply_zone(await self._db.runtime())
        except BaseException:
            await self._brain.shutdown()
            raise
        return self

    async def __aexit__(
        self, typ: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._brain.shutdown()

    def _apply_zone(self, runtime: Row) -> None:
        zone = runtime.get("timezone", "UTC")
        if zone != self._brain.profile.timezone:
            self._brain.apply_profile(replace(PROFILE, timezone=zone, locale_city_label=zone.split("/")[-1]))

    async def status(self) -> Row:
        async with self._db.read_snapshot():
            state = await self._brain.expectations(self._scope)
            active = (await self._brain.goals(self._scope))["active"]
            return {
                "version": VERSION,
                "runtime": await self._db.runtime(),
                "world": self._scope,
                **await self._db.totals(),
                "beliefs": state["beliefs"],
                "awaiting": active["command"] if active else None,
            }

    async def source_trust(self, source_id: str) -> Row:
        """Estimate confirmation frequency for one source in this room, without reading any document."""
        if not self.room:
            return dict(status="unavailable")
        async with self._db.read_snapshot():
            memory = await content.knowledge(self._db, self.room.room_id, self._brain.clock.now_utc())
            if memory is None:
                return dict(status="unavailable")
            return dict(status="ready", **memory.ledger.score(source_id))

    async def semantic_memory(self) -> Row:
        """Textual claims only. Rebuild from verified readings without opening documents."""
        if self.room is None:
            return dict(status="unavailable")
        async with self._db.read_snapshot():
            memory = await content.knowledge(self._db, self.room.room_id, self._brain.clock.now_utc())
            if memory is None:
                return dict(status="unavailable")
            return dict(status="ready", room=self.room.room_id, locations=memory.locations, history=memory.history)

    async def memory(self, source_id: str) -> Row:
        async with self._db.read_snapshot():
            entry = await self._brain.memory_source(self._scope, source_id=source_id)
            return {**entry, "original": await self._db.original(source_id)}

    async def process(self, data: Row) -> Row:
        event = mock.parse.validate_python(data)
        request = event.journal_json() if isinstance(event, mock.Observation) else event.model_dump_json()
        async with self._db.turn():
            saved = await self._db.existing(event.id, request)
            if saved is not None:
                return {"id": event.id, "duplicate": True, "previous_status": saved["status"]}
            runtime = await self._db.runtime()
            self._apply_zone(runtime)
            if isinstance(event, mock.Tick) and runtime.get("running"):
                raise ValueError("The live scheduler owns the clock")
            at = self._brain.clock.now_utc().isoformat()
            result = await self._apply(event)
            result.update(id=event.id, duplicate=False)
            await self._db.save(event.id, request, result, at)
            return result

    async def _observation(self, uid: str, stage: str, author: str, body: Row) -> str:
        eid = uid + "." + stage
        sid = "mock." + eid
        text = json.dumps(body, sort_keys=True, allow_nan=False)
        now = self._brain.clock.now_utc()
        await self._db.source(sid, uid, text)
        accepted = await self._brain.ingest_message(
            scope_id=self._scope,
            event_id=eid,
            user_input=text,
            explicit_appraisal=Appraisal(
                reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection=""
            ),
        )
        if not accepted["event_applied"]:
            raise RuntimeError("Internal observation already applied")
        # Observations are measurements inside this mock world only.
        await self._brain.record_memory_source(
            self._scope,
            source=MemorySource(
                source_id=sid,
                event_id=eid,
                channel="observation",
                observer_id="mock-core",
                author_id=author,
                kind="observed",
                occurred_at=now,
            ),
        )
        return eid

    async def _heartbeat(self, *, seq: int | None = None) -> Row:
        beat = await self._brain.heartbeat_tick(
            self._scope, commit_proactive_send=False, quiet_attention=self._agents.attend,
        )
        sleep = beat["learning"].get("auto_sleep") or {}
        if sleep.get("error") or beat.get("reservation_id"):
            raise RuntimeError("Invalid offline heartbeat")
        memory = beat["memory"]
        # Read after consolidation. The heartbeat's homeostasis field precedes it.
        fast = await self._brain.emotions.get_emotional_state(self._scope)
        hm = (await self._brain.fatigue_state(self._scope))["homeostasis"]
        modes = await self._brain.modes.snapshot_readonly(self._scope, at=self._brain.clock.now_utc())
        now = self._brain.clock.now_utc()
        impulse = await advance_interest(self._db, memory, fast, now, seq)
        previous = await self._db.private_intentions()
        decision = await consider_wishes(self._db, memory, fast, now, seq)
        opportunity = await seek(self._db, previous, memory, fast, now)
        search = await object_search.advance(self, memory, fast, now, opportunity, sleeping=bool(sleep.get("ran")))
        check = await inspection.advance(self, memory, fast, now, opportunity, search, sleeping=bool(sleep.get("ran")))
        choice = await competition.advance(self, memory, fast, now, opportunity, search, check, sleeping=bool(sleep.get("ran")))
        if choice is None:
            contest: Row = dict(status="idle")
            follow = await retry.advance(self, memory, fast, now, opportunity, search, check, sleeping=bool(sleep.get("ran")))
        else:
            contest, follow = choice
        verification = contest.pop("verification", dict(status="idle", debited=0.0))
        reading = contest.pop("content", dict(status="idle", changed=False))
        if reading["changed"] and reading["status"] == "evaluated":
            fast = await self._brain.emotions.get_emotional_state(self._scope)
        if any(item.get("debited") for item in (search, check, follow, contest, verification)):
            hm = (await self._brain.fatigue_state(self._scope))["homeostasis"]
        # Both samples belong to this transaction. The first already includes quiet recovery.
        consolidation = {}
        valuation = await latest_valuation(self._db, now)
        if sleep.get("ran"):
            consolidation["consolidation"] = dict(
                epoch=hm["sleep_epoch"], before=beat["homeostasis"]["rails"]["v_cognitive"],
                after=hm["rails"]["v_cognitive"], outcomes=sleep["outcomes_used"],
            )
        return {
            "status": "tick",
            "mood": beat["mood"],
            "night": fast["is_night"],
            "emotions": fast["state"],
            "modes": {k: v.amplitude for k, v in modes.items()},
            "sleep_epoch": hm["sleep_epoch"],
            "rails": hm["rails"],
            "sleep": bool(sleep.get("ran")),
            **consolidation,
            "working": len(memory.get("working", [])),
            "synaptic": memory["synaptic"],
            "anticipation": await latest_anticipation(self._db, now, night=fast["is_night"]),
            "valuation": valuation,
            "experience": await experience.latest(self._db, now),
            "affect_value": await affect_value.latest(self._db, valuation),
            "significance": memory.get("significance", dict(status="idle", reason="no_objects", changed=False)),
            "impulse": impulse,
            "private_intention": decision,
            "opportunity": opportunity,
            "object_search": search,
            "inspection": check,
            "retry": follow,
            "competition": contest,
            "content": reading,
            "verification": verification,
            **{key: (memory.get(key) or {}).get("status") for key in ("revisit", "priority", "desire", "reappraisal")},
            "sent": False,
        }

    async def _apply(self, event: mock.Event) -> Row:
        if isinstance(event, mock.Tick):
            return await self._heartbeat()
        goals = await self._brain.goals(self._scope)
        active = goals["active"]
        tick = 1 + (goals["history"][-1]["tick"] if goals["history"] else 0)
        if isinstance(event, mock.Feedback):
            if not active or active["phase"] != "observing" or active["command"]["command_id"] != event.command_id:
                raise ValueError("No matching command awaiting an effect")
            return await self._feedback(event, active, tick)
        if active:
            raise ValueError("Close the pending trial with seen, not_seen or unknown")
        if isinstance(event, mock.Observation):
            return await observe(self, event)
        if isinstance(event, mock.Example):
            # Explicit prior examples must never be injected by a normal encounter.
            key = mock.KEYS[event.action]
            history = (await self._brain.expectations(self._scope))["history"]
            if any(row["key"] == key and row["outcome"] == "occurred" for row in history):
                raise ValueError("An example cannot overwrite supported experience")
            eid = await self._observation(event.id, "trial", "mock-history", {"trial": event.action})
            prediction = "prior." + event.id
            await self._brain.open_expectation(self._scope, expectation_id=prediction, key=key, source_event_id=eid)
            end = await self._observation(event.id, "result", "mock-history", {"effect": event.effect})
            state = await self._brain.resolve_expectation(
                self._scope, expectation_id=prediction, outcome_event_id=end, outcome=mock.OUTCOMES[event.effect]
            )
            return {"status": "example", "action": event.action, "belief": state["beliefs"][key]}
        return await self._encounter(event, tick)

    async def _withdraw(self, uid: str, detected: str) -> str:
        end = await self._observation(uid, "withdraw", "mock-detector", {"closed": detected})
        await self._brain.observe_scene(
            self._scope, event_id=end, source="observed", facts=[{**mock.TARGET, "value": None, "replaces": detected}]
        )
        return end

    async def _encounter(self, event: mock.Encounter, tick: int) -> Row:
        uid = event.id
        a, b, c, check = event.samples
        detected = await self._observation(uid, "detection", "mock-detector", {"samples": [a, b, c]})
        stable, still_present = mock.detect(event)
        if not stable:
            return {"status": "hold", "reason": "unstable_detection"}
        await self._brain.observe_scene(self._scope, event_id=detected, source="observed", facts=[dict(mock.TARGET)])
        choices = mock.menu(tick + 3)
        plan = await self._brain.consider_goals(self._scope, event_id=detected, tick=tick, opportunities=choices)
        if not plan["active"]:
            await self._withdraw(uid, detected)
            return {"status": "hold", "reason": plan["reason"]}
        if not still_present:
            lost = await self._withdraw(uid, detected)
            await self._brain.consider_goals(self._scope, event_id=lost, tick=tick + 1, opportunities=[])
            return {"status": "hold", "reason": "lost_before_claim"}
        fresh = await self._observation(uid, "fresh", "mock-detector", {"check": check})
        claim = await self._brain.claim_goal(
            self._scope, goal_id=plan["active"]["goal_id"], event_id=fresh, tick=tick + 1, opportunities=choices
        )
        command = claim["command"]
        if not command:
            closed = await self._withdraw(uid, detected)
            await self._brain.consider_goals(self._scope, event_id=closed, tick=tick + 2, opportunities=[])
            return {"status": "hold", "reason": claim["reason"]}
        cid = command["command_id"]
        action = command["action"]
        forecast = await self._brain.open_expectation(
            self._scope, expectation_id="effect." + cid, key=mock.KEYS[action], source_event_id=fresh
        )
        prediction = next(p["prediction"] for p in forecast["pending"] if p["expectation_id"] == "effect." + cid)
        receipt = mock.render(claim)
        valid = (
            receipt.get("status") == "completed" and receipt.get("started") is True and receipt.get("ended") is True
            if action == "nod"
            else receipt.get("status") == "target_confirmed" and receipt.get("gaze") == [-0.3, 0.0, 1.0]
        )
        if receipt.get("command_id") != cid or not valid:
            raise RuntimeError("Invalid mock receipt")
        eid = await self._observation(uid, "receipt", "mock-body", receipt)
        await self._brain.record_goal_step(self._scope, command_id=cid, event_id=eid, executed=True)
        await self._withdraw(uid, detected)
        return {
            "status": "observing",
            "action": action,
            "prediction": prediction,
            "receipt": receipt,
            "evidence": claim["active"]["evidence"],
            "source_id": "mock." + detected,
        }

    async def _feedback(self, event: mock.Feedback, active: Row, tick: int) -> Row:
        action = active["command"]["action"]
        eid = await self._observation(
            event.id, "effect", "mock-observer", {"command_id": event.command_id, "effect": event.effect}
        )
        state = await self._brain.resolve_expectation(
            self._scope,
            expectation_id="effect." + event.command_id,
            outcome=mock.OUTCOMES[event.effect],
            outcome_event_id=eid,
        )
        deadline = active["deadline"]
        result = await self._brain.consider_goals(
            self._scope,
            event_id=eid,
            tick=tick,
            opportunities=mock.menu(deadline, action if event.effect == "seen" else None),
            effect_command_id=event.command_id,
        )
        if result["active"]:
            end = await self._observation(event.id, "end", "mock-clock", {"expired": deadline})
            result = await self._brain.consider_goals(
                self._scope, event_id=end, tick=deadline + 1, opportunities=mock.menu(deadline)
            )
        return {
            "status": result["status"],
            "effect": event.effect,
            "action": action,
            "belief": state["beliefs"][mock.KEYS[action]],
            "source_id": "mock." + eid,
        }
