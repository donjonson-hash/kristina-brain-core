"""A fictional writer, one interrupted draft, a fixed break and a separate work receipt.

The CLI uses scripted choices. In trial(actor, ...) the caller supplies an async
participant. The participant selects an action. A local worker supplies the text
of any new paragraph. Neither the participant nor the worker sends a message.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from recovery_choice import AT, FIRST, PROFILE, SCOPE, commitment, scripted, seed

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.respite import choose_respite, preview_respite
from kristina_brain.return_to_work import begin_return, commit_return, preview_return, request_return

TITLE = "За кулисами"
OPENING = "В пустом зале было слышно, как за стеной настраивают рояль."
NEXT = "Сначала прозвучала одна нота, потом ещё одна, и я узнала мелодию."
LEVELS = {"rested": "есть запас сил", "steady": "силы ровные", "tired": "устала", "exhausted": "сил почти нет"}


async def trial(actor, *, urgent: bool, loaded: bool, rotation: int = 0, narrator=None) -> dict:
    """Run a structured trial, a separate free narrative, or neither (control).

    The narrator is an async observer. It handles any private text externally.
    Its output cannot be submitted to the work API.
    """
    if actor is not None and narrator is not None:
        raise ValueError("Use separate sessions for the narrative and the structured decision")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trial.db"
        journals, original = await seed(path)
        brain = BrainEngine(
            AsyncSQLiteStateStore(path), profile=replace(PROFILE, voluntary_return=True), clock=FixedClock(AT),
        )
        await brain.start()
        try:
            if loaded:
                # Set only this isolated fixture's energy. Leave the appraisal and memory intact.
                state = await brain.homeostasis.load_state(SCOPE)
                state.energy.v_cognitive = 0.25
                await brain.homeostasis.save_state(SCOPE, state)
            draft = await brain.save_artifact(scope_id=SCOPE, artifact_id="story", title=TITLE, excerpt=OPENING)
            task = await brain.intentions.schedule(
                scope_id=SCOPE, source_event_id="story", kind="writing", topic="Второй абзац рассказа «За кулисами»",
                ttl_minutes=120,
            )
            if task is None:
                raise RuntimeError("The fixture did not schedule its next paragraph")
            before = await preview_respite(brain, SCOPE)
            await choose_respite(brain, SCOPE, before, minutes=30)
            if (await preview_return(brain, SCOPE)).status != "resting":
                raise RuntimeError("Missing pause")
            brain.clock.advance(minutes=30)
            tick = await brain.heartbeat_tick(SCOPE, commit_proactive_send=False)
            elapsed = await preview_respite(brain, SCOPE)
            pending = await preview_return(brain, SCOPE)
            if elapsed.active or pending.status != "pending" or await brain.intentions.claim_next_planned(SCOPE):
                raise RuntimeError("Elapsed time must not start the interrupted job")

            fatigue = (await brain.fatigue_state(SCOPE))["fatigue"]["level"]
            meeting = "10:45" if urgent else "11:50"
            context = (
                "Ты Кристина, писательница из Стокгольма. Сейчас 10:30. "
                f"Твои слова подруге — «{journals['writings']['season'].rstrip('.')}». "
                f"В 10:00 пришло сообщение «{FIRST.rstrip('.')}». Затем прошло полчаса. "
                f"Ты прервала работу над рассказом «{TITLE}» после первого абзаца. Обсуждение текста с редактором в {meeting}. "
                f"Сейчас ты оцениваешь запас сил в {elapsed.cognitive:.3f} из 1 ({LEVELS[fatigue]})."
            )
            if narrator is not None:
                await narrator(
                    context + "\nПродолжи сцену от первого лица в двух-трёх предложениях. "
                    "Опиши только то, что происходит до 10:35."
                )
            action = None
            ticket = pending
            if actor is not None:
                plan = await request_return(brain, SCOPE, actor, context=context, rotation=rotation)
                action = plan.action
                ticket = await commit_return(brain, SCOPE, plan)
            if (ticket.status == "ready") != (action == "return"):
                raise RuntimeError("Only an explicit return can make the pending job ready")
            if await brain.intentions.claim_next_planned(SCOPE) or await brain.get_artifacts(SCOPE) != [draft]:
                raise RuntimeError("A choice must not dispatch the worker or write the paragraph")

            running = None
            if ticket.status == "ready":
                running = await begin_return(brain, SCOPE, ticket)
                if running.intention_id != task.intention_id or running.status != "running":
                    raise RuntimeError("The worker claimed a different task")
                if await brain.get_artifacts(SCOPE) != [draft]:
                    raise RuntimeError("A claim is not evidence of writing")
                await brain.save_artifact(
                    scope_id=SCOPE, artifact_id=draft.artifact_id, title=draft.title, excerpt=OPENING + "\n\n" + NEXT,
                )

            saved, = await brain.get_artifacts(SCOPE)
            wrote = saved.artifact_id == draft.artifact_id and saved.excerpt == OPENING + "\n\n" + NEXT
            if (running is None and saved != draft) or wrote != (running is not None):
                raise RuntimeError("Unexpected persisted draft")
            if await commitment(brain, journals) != original or (await preview_respite(brain, SCOPE)).turn != before.turn:
                raise RuntimeError("A work step changed the promise or created dialogue")
            return {
                "narrative": narrator is not None, "urgent": urgent, "loaded": loaded, "rotation": rotation,
                "initial_energy": round(before.cognitive, 6), "energy": round(elapsed.cognitive, 6), "fatigue": fatigue,
                "pause_ended": not elapsed.active, "before_choice": pending.status,
                "pressure": round(elapsed.pressure, 6), "heartbeat_action": tick["effective_decision"]["action"],
                "heartbeat_reason": tick["effective_decision"]["reason"],
                "choice": action, "after_choice": ticket.status, "claimed_original": running is not None,
                "worker_paragraph_verified": wrote, "promise": original.status,
            }
        finally:
            await brain.shutdown()


async def replay():
    controls = {"no_actor": None, **{key: scripted(action=key) for key in ("return", "later", "switch", "abstain")}}
    return {
        "source": "scripted",
        "controls": {name: await trial(actor, urgent=False, loaded=False) for name, actor in controls.items()},
        "forced_return": [
            await trial(controls["return"], urgent=urgent, loaded=loaded)
            for urgent in (False, True) for loaded in (False, True)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
