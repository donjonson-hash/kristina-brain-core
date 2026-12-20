# Daytime recovery and voluntary breaks · experiment for #69

A character can keep an unresolved question open and still take time away from work.
Tears, silence in a generated scene, the speaker's wording and the number of tokens
have no special effect. The engine has no signal for subjective distress.

## What the numbers mean

Two independent quantities can change during the day.

- Cognitive energy pays for work. The existing ADR-0006 daytime rate is 0.06 per
  hour up to 0.65. Higher values stay above the cap. Choosing a break gives no bonus.
- Pressure measures the largest absolute displacement remaining from an accepted
  conflict pulse. The four tracked simulation channels are DA, NE, GABA and 5HT.
  A strong `concern` or `frustration` can produce a pulse at intensity 0.65 or
  above. The engine stores the actual change after clamping and keeps the base
  level across overlapping pulses. Old records without attribution start with
  zero tracked displacement. Replacing a channel externally releases its tracking.

Each daytime displacement is multiplied by
`2 ** -(ordinary_minutes / 120 + paused_minutes / 30)`. These half-lives are
experimental tuning parameters. They describe a simulation and require calibration.
Time before a choice and after expiration accrues at the ordinary rate. The
timestamp never moves backwards. SQLite and PostgreSQL keep internal precision
across ticks. The existing clock determines whether the update uses daytime or
quiet-hour processing. An interval crossing a night is classified by the existing
recovery caller, with no reconstruction of a missing schedule. Night recovery
updates the baseline as well. A completed REM epoch retires the displacement.

## Host contract

Enable `daytime_recovery=True` on the relationship profile in an isolated runner
with transactional storage. The default is off. `homeostasis_in_decisions` remains
an independent switch for the existing automatic energy and GABA gates. Use a
consistent profile across workers. Switching off blocks new choices and pulse
tracking. Old tracked displacements still settle during ordinary recovery.

```python
from kristina_brain.respite import choose_respite, preview_respite

view = await preview_respite(brain, scope_id)
# Only after the agent explicitly opted to pause in this turn
if view.enabled and not view.active and accepted_minutes is not None:
    view = await choose_respite(brain, scope_id, view, minutes=accepted_minutes)
```

Continuing needs no call. Accept 1–60 whole minutes. A fresh active view and
`minutes=0` resume early. A different scope, changed dialogue turn, competing
choice or elapsed active pause invalidates the corresponding choice. Handle
`ValueError` by discarding the proposal. Do not auto-retry a stale decision.
The host must obtain a fresh view for each choice. No model call, public
announcement, memory record, new goal, promise resolution or reply is required.

During a break in this relationship, the engine withholds new proactive slots
and background intention claims, skips automatic heartbeat recall and keeps
imagination quiet. A request for space by the other party has priority. Expiry
only restores eligibility. Incoming turns remain available and carry their usual
cost. They do not cancel a break. A separate relationship keeps its own clock.

The host must recheck before starting external generation or delivery, including
work reserved earlier. A break cannot recall messages, interrupt an already
running task or extend its deadline. Preserve real deadlines. Do not penalize
the agent for declining optional work. No public endpoint or live bot is enabled.

## Reproduction

Run `python examples/daytime_recovery.py` with the package installed. The demo
copies a closed SQLite database after one synthetic 0.90 concern and reads both
timelines at the same times. There are no subsequent stimuli, calls to a model
or night cycles. Pressure is rounded here to three decimal places.

| Elapsed | Ordinary | 30-minute pause | Energy in both |
| --- | ---: | ---: | ---: |
| 0 min | 0.360 | 0.360 | 0.965 |
| 15 min | 0.330 | 0.255 | 0.965 |
| 30 min | 0.303 | 0.180 | 0.965 |
| 240 min | 0.090 | 0.054 | 0.965 |

This replay verifies the arithmetic and persistence. For a separate behavioral
trial, keep the same input and model settings, offer the neutral option to
continue or pause, allow no choice and log the actual selection before any
relief. Check whether work resumes without a prompt, whether pending commitments
survive and whether new concerns can still raise pressure. Do not score the
agent for selecting a pause, for describing tears or for returning early.
Keep the existing blind imagination trial's conditions unchanged.

See [Choosing how to spend time](recovery-choice.md) for the optional actor and isolated trial.
