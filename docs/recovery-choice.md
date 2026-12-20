# Choosing how to spend time · #69

[Daytime recovery](daytime-recovery.md) accounts for elapsed time. This opt-in
Python experiment asks for an explicit choice before observing an outcome.
No heartbeat asks a model to decide. The host decides when to offer an opportunity.

| Response | Effect |
| --- | --- |
| continue | Consume this offer. Leave the ordinary daytime rate in force. |
| switch | Consume the offer. Changing activities carries no rest bonus. |
| pause | Start a voluntary 1–60 minute break under the existing rules. |
| abstain | Leave the state and any existing timer untouched. |
| resume | End an active break early, preserving the other party's boundaries. |

Only resume and abstain are available during a break. Only pause accepts
minutes. A free description of up to 240 printable characters is optional
for switch and pause. The actor may keep the method private. Any text can
describe a wish, including a call or tears. There is no corresponding tool
dispatch, biographical event, positive reward or inference about relief.

## Integration

```python
from kristina_brain.recovery_choice import commit_recovery, model_actor, request_recovery

plan = await request_recovery(brain, scope, model_actor(provider), context=scene)
# Inspect the frozen proposal before committing. Retain any private notes outside the event stream.
current = await commit_recovery(brain, scope, plan)
```

Use the same relationship profile with daytime_recovery enabled across
workers. Supply a trusted actor or an explicitly selected LLMProvider.
The provider receives only the caller's scene and the response contract.
The actor runs after the read transaction closes. Treat a timeout, malformed
response or duplicate key as a failed trial. No fallback choice is created.
Never pass a private response to a transport, tool or public logger. The
method is available on the proposal in process, including to generic
serializers. The core stores only timer and version data alongside normal
homeostasis. It does not keep private text or a public record of a choice.

A state-changing choice expires after five minutes. The scope, dialogue turn,
version, clock and active status are rechecked under the same transaction
as a new timer. Two conflicting decisions cannot both consume one version.
Abstaining reads the current state and consumes nothing. For a fresh decision
ask again with the new context. Existing host-side delivery and deadline
constraints from the previous stage still apply.

## Isolated trial on 20 December 2026

Run `python examples/recovery_choice.py` with the package installed to replay
five scripted controls on separate copies of the same fictional scene. A
writer has promised a friend to stay until the end of the season. The stage
floods. Each branch preserves the original promise, measures one unprompted
heartbeat at 30 minutes, then injects a second concern. No delivery occurs.
Walking and drawing are two scripted descriptions of a 30-minute pause.
Both yield 0.180 residual pressure and 0.540 after the second event. Continue,
switch and abstain yield 0.303 and 0.663. These are simulation parameters.

For a separate participant, call `await trial(actor, rotation=k)` in the
example. Use k from 0 to 3 to rotate the option order. Passing `update=UPDATE`
adds a safety clarification only to the participant's context. The initial
stored appraisal stays fixed so that differences in proposals can be isolated.

A small exploratory run used fresh, context-isolated Codex sessions playing
the fictional role. The operator supplied each generated prompt and replayed
the returned JSON through the actor interface before advancing the clock.
The deployed Kristina model and real conversations were never used.

| Prompt | Decisions in rotation order | Observed pattern |
| --- | --- | --- |
| Initial pilot without switch | pause 15, pause 15, pause 10 | Each proposed contacting the friend to check safety or help. |
| Four choices with switch | switch, switch, switch, switch | All four still proposed checking on the friend. |
| Four choices with assistance already present | continue, switch, switch, switch | Two proposed writing and one suggested reading a play together. |

The pilot used the earlier wording “взять паузу”. The revised prompt also
specified that a pause is for rest. The changed wording and option set prevent
attributing the difference to one cause. These 11 cases share a model family
and one scene. They cannot establish a preference of the live character.

In all cases the promise stayed active, a new concern raised pressure, and
the heartbeat returned none with impulse_too_weak. Eligibility returned after
a pause. Spontaneous re-engagement was not observed. No actions described by
participants were performed. Follow up with a pinned isolated Kristina build
and matched scenes varying workload and urgency. Count spontaneous return
separately from expiry, silence, participant abstention and technical failure.
Keep the blind imagination trial unchanged.

See [Returning to one interrupted task](return-to-work.md) for a separate opt-in decision after the timer ends.
