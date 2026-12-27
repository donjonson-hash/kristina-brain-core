"""Ingest a lab observation inside the journal transaction owned by AutonomousCore.process."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..appraisal import Appraisal
from ..provenance import MemorySource
from . import affect_value, experience, mock, object_search
from .anticipation import anticipate, review
from .significance import subject_of
from .valuation import measure_contact

if TYPE_CHECKING:
    from . import AutonomousCore


async def observe(core: AutonomousCore, event: mock.Observation) -> dict[str, Any]:
    brain, scope = core._brain, core._scope
    source_id = "mock." + event.id
    at = brain.clock.now_utc()
    subject = await subject_of(core._db, event.consequence_of, at) if event.consequence_of else None
    before = (await brain.emotions.get_emotional_state(scope))["state"]
    if event.availability:
        target = await core._db.get_memory_entry(scope, "mock." + event.availability.event_id)
        original = await core._db.resolve_original(target["source"]) if target else None
        if not original or original.get("type") != "lab_observation" or original.get("availability"):
            raise ValueError("Availability must refer to an existing lab observation in this world")
    await core._db.source(source_id, event.id, event.journal_json())
    turn = await brain.ingest_message(
        scope_id=scope,
        event_id=event.id,
        user_input=event.text,
        memory_cues=list(event.cues),
        explicit_appraisal=Appraisal(event.reaction, event.intensity, event.text, "keep", "", ""),
    )
    if not turn["event_applied"] or turn["scheduled_intention_id"]:
        raise RuntimeError("Unexpected lab observation state")
    recorded = await brain.record_memory_source(
        scope,
        source=MemorySource(
            source_id=source_id,
            observer_id="mock-core",
            author_id="mock-experiment",
            channel="observation",
            kind="observed",
            event_id=event.id,
            occurred_at=at,
        ),
    )
    if not recorded["applied"]:
        raise RuntimeError("Lab source already registered")
    extra: dict[str, Any] = {}
    if event.objects or event.consequence_of:
        entry = await core._db.get_memory_entry(scope, source_id)
        if not entry:
            raise RuntimeError("Missing object source")
        revision = entry["source"]["revision"]
        if event.objects:
            await core._db.record_objects(event.id, revision, event.objects)
            if len(event.objects) == 1:
                reserves = await brain.homeostasis.load_state(scope)
                fast = turn["fast_state"]
                current = dict(loneliness=fast["state"]["loneliness"], v_cognitive=reserves.energy.v_cognitive)
                extra["anticipation"] = await anticipate(core._db, event.id, event.objects[0], revision,
                                                         at, current, fast["is_night"],
                                                         presentation=(extra, fast["state"]))
        elif event.consequence_of and subject:
            await core._db.link_consequence(event.consequence_of, subject, event.id, revision)
    elif event.availability:
        await core._db.index_availability(event.availability.event_id, source_id)
        if not event.availability.available:
            await object_search.note_absence(core._db, event, at)
    elif event.expectation:
        await brain.open_expectation(
            scope, expectation_id=event.expectation, key=event.expectation, source_event_id=event.id,
        )
    elif event.resolves:
        await brain.resolve_expectation(
            scope, expectation_id=event.resolves, outcome_event_id=event.id, outcome="occurred",
        )

    after = turn["fast_state"]["state"]
    if event.contact_turns is not None and subject and event.consequence_of:
        extra["valuation"] = await measure_contact(core, subject, event.id, event.contact_turns, at)
        extra["affect_value"] = await affect_value.review(core._db, event.consequence_of, subject, extra["valuation"])
        baseline = after
        after = (await brain.emotions.get_emotional_state(scope))["state"]
        if event.contact_turns and extra["valuation"]["status"] == "measured":
            extra["contact_scales"] = dict(baseline)
            check = await experience.review(core._db, event.consequence_of, subject, at)
            if check:
                extra["experience"] = check
    elif event.experience_of:
        extra["experience"] = await experience.freeze(core._db, event.experience_of, event.id, before, after, at)
    if event.consequence_of:
        comparison = await review(core._db, event.consequence_of, event.id, at, extra.get("valuation"))
        if comparison:
            extra["review"] = comparison
    notes = (await brain.memory_source(scope, source_id=source_id))["interpretations"]
    state = await core._db.get_expectation_state(scope) or {}
    return {
        "status": "observed",
        "source_id": source_id,
        "at": at.isoformat(),
        "before": before,
        "after": after,
        **extra,
        "zones": [n["zone"] for n in notes],
        "valences": [n.get("valence") for n in notes if n["zone"] == "emotional"],
        "keys": len(state.get("revisit_keys", [])),
        "pending": len(state.get("pending", [])),
        "tick": (await core._db.runtime()).get("ticks", 0),
    }
