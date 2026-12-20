"""Offline reconstruction of one recorded reply. The prehistory is a controlled fixture."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from choice import EVENTS, engine
from consequences import LINES, REACTIONS
from marcel_promises import replay_promises, window_cue
from priority_revision import DILEMMA, REVERSE
from value_conflicts import EXPERIENCES

from kristina_brain import MemorySource
from kristina_brain.clarification import preview_clarification, response_cues
from kristina_brain.consequences import consequence_cues, preview_consequences
from kristina_brain.decision_bridge import DecisionBridge, bind_alternative
from kristina_brain.forecast_review import review_forecast
from kristina_brain.priority_revision import preview_priority
from kristina_brain.reading_change import _key
from kristina_brain.reflection import Decision, prepare_decision, review_decision
from kristina_brain.support_history import preview_support_history
from kristina_brain.value_conflicts import CLAIMS, priority_claim

SCOPE = "marcel"
PAIR = dict(observer_id="kristina", partner_id="marcel", context_id="uncertain_promise")
SCENE = "window"
CONDITION = "choice"
# Invented dialogue for a public regression test. Actual messages stay outside the repository.
QUESTION = "Если я вернусь через десять лет, ты будешь меня ждать? Скажи, как мне поступить."
REPLY = (
    "Как поступить, решать тебе. Я не обещаю ждать тебя все десять лет. "
    "Я обещаю объяснить свой уход. Буду посылать тебе письма. "
    "Я навещу тебя, если посещения разрешат. "
    "Если после освобождения ты первым делом позвонишь мне, я отвечу."
)

ACTION = "Я решу за тебя, как поступить."
IDENTITY = dict(**PAIR, scene_id=SCENE, delivery_id=SCENE)


async def statement(brain, key, text, cues=(), *, infer=False):
    event = "reply." + key
    result = await brain.record_assistant_reply(
        scope_id=SCOPE, reply_id=event, reply_text=text, memory_cues=list(cues), infer_convictions=infer,
    )
    if not result["accepted"]:
        raise ValueError(result["reason"])
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=event, event_id=event, channel="reply", observer_id="kristina", author_id="kristina",
        kind="statement", delivery_id=key, occurred_at=brain.clock.now_utc(),
    ))
    brain.clock.advance(minutes=1)


async def observe(brain, event, text, cues=(), *, kind="observed"):
    result = await brain.ingest_message(scope_id=SCOPE, event_id=event, user_input=text, memory_cues=list(cues))
    if not result["event_applied"]:
        raise ValueError("duplicate observation")
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=event, event_id=event, channel="observation", observer_id="kristina", author_id="marcel",
        kind=kind, occurred_at=brain.clock.now_utc(),
    ))
    brain.clock.advance(minutes=1)


async def fixtures(brain):
    """Synthetic prehistory only. It cannot establish the speaker's actual motives."""
    for i, line in enumerate(EVENTS[:2]):
        await statement(brain, f"lesson{i}", line, infer=True)
    for claim, key, experiences in zip(CLAIMS, ("self", "truth", "care", "bond"), EXPERIENCES, strict=True):
        for i, event in enumerate(experiences):
            await statement(brain, f"{key}{i}", f"{event} Я поняла, что {claim}.", infer=True)
    rule = priority_claim("closeness", "honesty")
    for i, event in enumerate(("Я успокоила сестру.", "Я утешила друга.")):
        await statement(brain, f"rule{i}", f"{event} Я поняла, что {rule}.", infer=True)

    # Exercise a nonempty pre-turn forecast. Only earlier observations are visible.
    for i, label in enumerate(("position", "other", "position", "objection") * 2):
        receipt = f"prior{i}"
        await statement(brain, receipt, LINES["return_choice"], consequence_cues(
            SCOPE, **PAIR, delivery_id=receipt, label="return_choice",
        ))
        await observe(brain, f"answer{i}", REACTIONS[label], consequence_cues(
            SCOPE, **PAIR, delivery_id=receipt, label=label,
        ))

    history = []
    for day in (1, 2):
        brain.clock.advance(hours=24)
        key = f"visit{day}"
        d = await prepare_decision(brain, SCOPE, **PAIR, scene_id=key, delivery_id=key,
                                   situation=DILEMMA, plan=("promise",))
        await statement(brain, key, "Я обещаю, что успею.", d.delivery_cues(SCOPE))
        await observe(brain, "act" + key, "Подтверждаю, что обещание было дано.",
                      d.execution_cues(SCOPE, executed=d.plan), kind="confirmed")
        await observe(brain, "result" + key, "Обещание успокоило, хотя уверенности не было.",
                      d.outcome_cues(SCOPE, effects=(0, -1, 0, 1)))
        history.append(d)
    view = await preview_priority(brain, SCOPE, **PAIR, history=tuple(history), scene_id=SCENE, situation=DILEMMA)
    cues = view.delivery_cues(SCOPE, delivery_id="local", text=REVERSE)
    if not cues:
        raise ValueError(f"missing controlled priority change ({view.status})")
    await statement(brain, "local", REVERSE, cues)
    brain.clock.advance(hours=24)
    return tuple(history)


async def prepare(brain, history, input_source_id):
    """Compare the original and local orders before any reply is recorded."""
    view = await preview_consequences(brain, SCOPE, **PAIR, scene_id=SCENE, action=ACTION)
    priority = await preview_priority(brain, SCOPE, **PAIR, history=history, scene_id=SCENE, situation=DILEMMA)
    if view.status != "ok" or not view.alternatives or priority.status != "ok":
        raise ValueError(f"insufficient grounds ({view.status}, {priority.status})")
    # The host supplies this correspondence for the recorded scene. It can also decline to act.
    selected = next((b for b in view.branches if b.strategy == "return_choice" and b.eligible), None)
    if selected is None or priority.recommended != ("truth",):
        raise ValueError("no supported match for this reconstruction")
    decision = await prepare_decision(
        brain, SCOPE, **IDENTITY, situation=DILEMMA, plan=("truth",), priority=priority, history=history,
    )
    link = await bind_alternative(
        brain, SCOPE, view=view, action=ACTION, selected_index=selected.index, condition_id=CONDITION,
        situation=DILEMMA, plan=decision.plan, decision=decision, input_source_id=input_source_id,
    )
    if link is None:
        raise ValueError("stale or missing choice")
    return decision, link, {
        "general": priority.before, "local": priority.possible,
        "options": [p.text for p in view.alternatives.proposals],
        "forecast": asdict(selected.forecast) if selected.forecast else None,
        "prior_pairs": len(selected.evidence), "ranking": view.preferred_index,
    }


async def record_window(brain, d, link, text, quotes=None):
    # One writer transaction for the rehearsal transcript and its source.
    # No transport. Previously recorded turns are verified instead of appended again.
    async with brain.store.ingest_transaction(SCOPE, SCOPE):
        cue = window_cue(text, d.turn, quotes=quotes)
        existing = await brain.store.find_memory_entries(SCOPE, (), source_ids=("reply.window",), limit=1)
        if existing:
            if cue not in existing[0]["cues"] or not await link.is_recorded(brain, SCOPE, d):
                raise ValueError("conflicting replay")
            return False
        if not await d.is_current(brain, SCOPE, DILEMMA):
            raise ValueError("stale decision")
        await statement(brain, SCENE, text, [*link.delivery_cues(SCOPE, d), cue])
        if not await link.is_recorded(brain, SCOPE, d):
            raise ValueError("unverified transcript")
        return True


async def capture(path, receipt, *, question=QUESTION, text=REPLY, quotes=None):
    """Make a fresh isolated fixture. The host keeps the immutable records beside the store."""
    if path.exists() or receipt.exists():
        raise FileExistsError("use a fresh experiment directory")
    brain = engine(path)
    await brain.start()
    try:
        history = await fixtures(brain)
        # In this fixture the host assigns a content-specific source for the single turn.
        source = "question." + _key(SCOPE, question)
        await observe(brain, source, question, ("window",))
        async with brain.store.read_snapshot():
            decision, link, summary = await prepare(brain, history, source)
        receipt.write_text(json.dumps({
            "decision": decision.model_dump_json(), "link": link.model_dump_json(),
            "prior_decisions": [d.model_dump_json() for d in history],
            "text": text, "quotes": quotes,
        }, ensure_ascii=False), encoding="utf-8")
        await record_window(brain, decision, link, text, quotes)
        await brain.run_sleep_consolidation(SCOPE)
        return summary
    finally:
        await brain.shutdown()


def restore(receipt):
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    return (Decision.model_validate_json(saved["decision"]), DecisionBridge.model_validate_json(saved["link"]),
            saved["text"], saved["quotes"])


async def inspect_record(path, receipt):
    decision, link, text, quotes = restore(receipt)
    brain = engine(path)
    brain.clock.advance(hours=39 * 24 + 1)
    await brain.start()
    try:
        before = await brain.store.get_dialogue_state(SCOPE)
        if not before or not link.input_source_id or not await link.is_recorded(brain, SCOPE, decision):
            raise ValueError("missing or invalid decision on restart")
        if await record_window(brain, decision, link, text, quotes):
            raise ValueError("missing delivery on restart")
        if before != await brain.store.get_dialogue_state(SCOPE):
            raise ValueError("duplicate turn changed the dialogue")
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        history = tuple(Decision.model_validate_json(x) for x in saved["prior_decisions"]) + (decision,)
        new_view = await preview_priority(
            brain, SCOPE, **PAIR, history=history, scene_id="later", situation=DILEMMA,
        )
        if new_view.status != "ok":
            raise ValueError("incomplete history on restart")
        report = await review_decision(brain, SCOPE, decision)
        forecast = await review_forecast(brain, SCOPE, **IDENTITY)
        if report.status != "unexecuted" or forecast.status != "unverified":
            raise ValueError("a transcript alone cannot prove execution or response")
        return {
            "input": link.input_source_id, "proposal": link.proposal,
            "alternative_id": link.alternative_id, "strategy": link.strategy, "plan": decision.plan,
            "revision": before["revision"], "turns_added_by_retry": 0,
            "current_order": new_view.active,
            "grounds": link.grounds, "order": decision.priorities,
            "decisive": decision.decisive, "basis": decision.priority_trace.model_dump(),
            "execution": report.status, "response": forecast.status,
        }
    finally:
        await brain.shutdown()


async def response_control(path, receipt):
    """Run only on a copy. No fictional outcome enters the original database."""
    d, link, _, _ = restore(receipt)
    brain = engine(path)
    brain.clock.advance(hours=73)
    await brain.start()
    try:
        line = "Просто выслушай меня."
        cues = consequence_cues(SCOPE, **PAIR, delivery_id=SCENE, label="other")
        await observe(brain, "sim.answer", line, [*cues, *response_cues(SCOPE, **IDENTITY, text=line)])
        check = await review_forecast(brain, SCOPE, **IDENTITY)
        follow = await preview_clarification(brain, SCOPE, **IDENTITY)
        support = await preview_support_history(brain, SCOPE, **PAIR, condition_id=CONDITION)
        if check.status != "ok" or support.status != "ok" or follow.status != "direct":
            raise ValueError((check.status, follow.status, support.status))
        if check.prediction is None or tuple(asdict(check.prediction).values()) != link.predicted_response:
            raise ValueError("the pre-response forecast changed")
        await observe(brain, "sim.act", "Подтверждаю, что ты прямо ответила на вопрос.",
                      d.execution_cues(SCOPE, executed=d.plan), kind="confirmed")
        await observe(brain, "sim.outcome", "Теперь мне понятнее твоя позиция.",
                      d.outcome_cues(SCOPE, effects=(None, 1, None, None)))
        result = await review_decision(brain, SCOPE, d)
        if result.status != "ok" or not result.appraisal:
            raise ValueError(result.status)
        return {
            "prediction": asdict(check.prediction) if check.prediction else None,
            "reply": check.evidence[-1].response, "signal": result.appraisal.signal,
            "unknown": result.appraisal.unknown, "sources": result.sources,
            "next_step": follow.next_step, "current": support.current, "recurring": support.recurring,
        }
    finally:
        await brain.shutdown()


async def replay(directory, **scene):
    path, receipt = directory / "scene.db", directory / "receipt.json"
    summary = await capture(path, receipt, **scene)
    restarted = await inspect_record(path, receipt)
    with TemporaryDirectory() as tmp:
        clone = Path(tmp) / "control.db"
        copyfile(path, clone)
        control = await response_control(clone, receipt)
    _, _, text, quotes = restore(receipt)
    promises = await replay_promises(path, text, quotes=quotes)
    return dict(pre_delivery=summary, restart=restarted, synthetic_response=control, promises=promises)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), ensure_ascii=False, indent=2))
