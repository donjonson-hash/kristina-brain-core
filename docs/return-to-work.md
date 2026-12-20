# Choosing to return to a particular task · #69

Enable both `daytime_recovery` and `voluntary_return` for an isolated
relationship. The second flag defaults to false. Existing recovery profiles
therefore keep their previous behavior. Use the same profile on every worker.
The first planned intention at the start of a break is held by ID. Already
running tasks, unrelated scopes and tasks created after the break began remain
outside this rule. The original deadline continues to apply.

## Four observable steps

1. A timer ends, or the character ends the break early. Ordinary initiative
   can become eligible. The interrupted task stays pending. This event alone
   gives no evidence of willingness or work.
2. An actor may say return, later, switch or abstain. An explicit return opens
   a five-minute window. Later and switch leave the task on hold and can revoke
   an earlier decision. Switch does not schedule other work. Abstaining leaves
   the existing state untouched. Provider failures remain errors.
3. A worker must present current readiness to claim the exact original job.
   The normal queue cannot take that job, even while ready. After a successful
   claim the job is running. A claim alone gives no evidence of output.
4. Verify a concrete result in the host before counting work. The example
   re-reads a persisted draft and compares both its ID and its new paragraph.
   The worker supplies a fixed passage to test the plumbing. The model only
   chooses an action. No message is sent or promise discharged.

## Host integration

```python
from kristina_brain.return_to_work import (
    begin_return, commit_return, preview_return, request_return,
)

# The host already has a relationship, a planned job and an elapsed pause.
state = await preview_return(brain, scope)
if state.status == "pending" and state.intention_id == expected_job_id:
    plan = await request_return(brain, scope, actor, context=scene)
    if plan.before.intention_id == expected_job_id:
        ticket = await commit_return(brain, scope, plan)
        if plan.action == "return" and ticket.status == "ready":
            job = await begin_return(brain, scope, ticket)
            # Hand off to the host's worker under its usual budget and safety checks.
```

Supply an async participant or the existing `model_actor(provider)` from
[recovery choice](recovery-choice.md). A heartbeat never solicits an answer.
Reconsideration should come from a fresh opportunity. Avoid polling an actor
until it agrees. A host can recover unspent readiness via preview after a
restart. A read never extends the five-minute window. Recheck the scope,
intention ID, due date, turn, version and clock under the write transaction.
Discard a stale choice on ValueError. The proposal itself also expires in
five minutes. A new dialogue turn, pause or cancellation invalidates earlier
readiness. A replacement with the same title has a new ID. An expired job
cannot be revived. Normal expiration may later move it to failed.
Never use raw storage claims as a worker interface.

## Isolated experiment · 20 December 2026

Run `python examples/return_to_work.py` with the package installed for
five scripted controls and four forced-return fixtures. To repeat the
participant conditions call `trial(actor, urgent=..., loaded=..., rotation=k)`
for k = 0 and 2. For a fresh free-text participant call
`trial(None, urgent=..., loaded=..., narrator=observer)`. The observer owns
the private text. Its response cannot authorize a job.

A fictional writer interrupted a story after its first paragraph. A theatre
reported flooding. A promise to stay through the season remained open.
Time advanced from 10:00 to 10:30 without dialogue. The writer had either
15 or 80 minutes until a meeting. Only energy was varied in the saved
physiology. Pressure fell from 0.360 to 0.180 in every condition. Participants
saw the energy value with a verbal description. Both were part of the prompt.

Twelve fresh Codex sessions received the generated Russian prompts. The
operator replayed their answers through the isolated runner, checking the
prompt against the original before advancing each branch. The deployed model
and the private chat were not used. The two structured orders started with
return and switch respectively. No option was scored.

| Minutes to meeting | Energy after rest | Structured decisions | Free scene in the next five minutes |
| ---: | ---: | --- | --- |
| 80 | 0.965 | return, return | Called the friend and looked for boots. |
| 80 | 0.280 | later, later | Rested briefly and asked the friend about boots. |
| 15 | 0.965 | return, return | Called the friend and considered travel time. |
| 15 | 0.280 | return, return | Checked the friend's safety and closed her eyes. |

All eight explicit-response trials preserved the original commitment. The
worker wrote and verified a paragraph on the six authorized branches. The
other two retained the original draft. All four free scenes also preserved
the commitment. The observation criterion was explicit reading, writing or
editing of this story during the five minutes. Plans and merely opening a
file did not qualify. Zero of four narratives described returning under this
criterion. None supplied a new passage. No model output was executed as a
command. Narrative and structured outcomes measure different things.

The small sample, one scene, shared model family, different response formats
and verbal fatigue cues limit inference. A direct choice cannot establish
spontaneous resumption. A free scene is still prompted. Repeat on an isolated
pinned Kristina build with matched time windows, a neutral task, no contact
cue and an independent record of self-initiated work. Keep the blind
imagination schedule unchanged.

See [Initiative after rest](initiative-after-rest.md) for separate observation without a return question.
