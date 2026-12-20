"""Positive controls for attention to an old goal and a timed reminder.

Each setup runs in its own fresh simulation before the pause. All observations
and the prior reply are fictional fixture records. No transport is connected.
"""
from datetime import timedelta

from kristina_brain import BrainEngine, MemorySource
from kristina_brain.artifacts import CreativeArtifact
from kristina_brain.intentions import DurableIntention


async def _observe(brain: BrainEngine, scope: str, event: str, text: str) -> None:
    turn = await brain.ingest_message(scope_id=scope, event_id=event, user_input=text)
    if not turn["event_applied"]:
        raise RuntimeError("The goal control needs a fresh observation")
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=event, event_id=event, observer_id="writer", author_id="editor",
        channel="observation", kind="observed", occurred_at=brain.clock.now_utc(),
    ))


async def goal_setup(brain: BrainEngine, scope: str, draft: CreativeArtifact) -> DurableIntention:
    """Establish a supported writing goal before the observation interval."""
    await _observe(brain, scope, "draft.started", "Открыт предыдущий черновик.")
    await brain.open_expectation(
        scope, expectation_id="paragraph", key="paragraph", source_event_id="draft.started",
    )
    await _observe(brain, scope, "draft.saved", "В предыдущем черновике сохранён новый абзац.")
    await brain.resolve_expectation(
        scope, expectation_id="paragraph", outcome_event_id="draft.saved", outcome="occurred",
    )
    await _observe(brain, scope, "draft.open", "Открыт текущий черновик.")
    decision = await brain.consider_goals(
        scope, event_id="draft.open", tick=2, opportunities=[{
            "metric": "writing", "keys": ["paragraph"], "level": 0, "value": 2.0, "deadline": 120,
            "actions": [{"name": "write", "cost": 1.0, "limit": 1}],
        }],
    )
    active = decision["active"]
    if not active or active["phase"] != "planned" or decision["command"] is not None:
        raise RuntimeError("Expected an unclaimed writing goal")
    task = await brain.intentions.schedule(
        scope_id=scope, source_event_id=active["source_event_id"], kind="writing", topic=draft.title,
        plan={"artifact_id": draft.artifact_id, "goal_id": active["goal_id"]}, ttl_minutes=120,
    )
    if task is None:
        raise RuntimeError("Could not bind the writing goal to a planned job")
    return task


async def reminder_setup(brain: BrainEngine, scope: str, draft: CreativeArtifact) -> DurableIntention:
    """A prior statement becomes eligible 15 minutes after a 30-minute break."""
    reply = "reply.reminder"
    await brain.record_assistant_reply(
        scope_id=scope, reply_id=reply, reply_text="Через сорок пять минут я вернусь к рукописи.",
    )
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=reply, event_id=reply, observer_id="writer", author_id="writer",
        channel="reply", kind="statement", delivery_id="reminder", occurred_at=brain.clock.now_utc(),
    ))
    task = await brain.intentions.schedule(
        scope_id=scope, source_event_id=reply, kind="writing", topic=draft.title,
        plan={"artifact_id": draft.artifact_id}, ttl_minutes=120,
    )
    if task is None:
        raise RuntimeError("Could not schedule the reminder control")
    await brain.remember_intention(
        scope, intention_id=task.intention_id, reply_id=reply, topic="writing",
        target={"subject": "draft", "relation": "next", "value": "paragraph"},
        not_before=brain.clock.now_utc() + timedelta(minutes=45),
    )
    return task
