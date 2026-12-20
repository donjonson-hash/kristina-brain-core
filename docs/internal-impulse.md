# Internal impulses after rest · #69

Can a dormant concern become salient, lose priority and subside with no
new dialogue? This optional projection follows [the observation in #86](initiative-after-rest.md).
A host can inspect a competition between unresolved expectations. The
output has no action field. It does not call an actor, schedule a job,
change memory or issue a return ticket. The heartbeat is unchanged.

## Use

Enable memory routing and daytime recovery on an isolated relationship
with local affect. The host retains the private watch in that relationship.

```python
from kristina_brain.impulse import begin_watch, preview_impulse

# Once during a voluntary break
watch = await begin_watch(brain, scope_id, observer_id=observer_id)
# At any later sample, on the same store
view = await preview_impulse(brain, watch)
```

Each read uses one snapshot and a fixed clock. A new turn, a change to the
memory revision, an early return or another pause invalidates the window.
Discard stale results. A clock before opening is an error. A scheduled
reminder, goal, planned job or artifact alone cannot supply a candidate.
Existing reminders elsewhere in the relationship are not a prompt audit.
Do not use this view to label a decision independent.

## What enters the calculation

An open expectation is a narrow proxy for an unfinished thought. The
experiment supplies it before the pause. It must still point to the same
observed or confirmed inbound event, revision, active semantic reading and
observer. Exclude prospective sources, predictions linked to delivered
replies, future observations, cleared and unaudited evidence. The current
emotional interpretation is a binary cue, independent of the story text.
The journal supplies at most 32 open expectations. No search phrase or
desired task ID is accepted.

For minutes t since natural pause end, let w(t, k) = (t/k) exp(1 − t/k).
During rest nothing competes. During night the view is quiet. Otherwise:

- Emotional component A = 0.8 w(t, 8) for an emotional source, zero otherwise.
- Curiosity component B = projected curiosity × 4p(1 − p) × w(t, 32), using
  the saved prediction p. The term 4p(1 − p) peaks at maximum uncertainty.
- Strength = 2^(−source age in minutes / 360) × projected cognitive energy
  × max(0, 1 − projected pressure) × [A + (1 − A)B].
- Below 0.30 the view stays quiet. Otherwise a lead below 0.05 produces
  conflict with no selection. A larger or equal lead gives a focus.

All coefficients are design hypotheses. The two time scales deliberately
give emotion an earlier peak. No time is fitted to a person. The strength
is a score, not a probability. Every preview recomputes from elapsed time,
so inserting an observation cannot build momentum. A new break can start
another wave for an unresolved source. No habituation is modeled yet.

## Replay on 20 December 2026

Run `python examples/internal_impulse.py` with the package installed.
[Recorded output](experiments/2026-12-20-impulse.json) uses Python 3.12 and
38 fresh SQLite databases. The synthetic profile, fixed start and artifact
come from #86. All setup ends before a 30-minute pause. There is no model,
worker, live heartbeat, private conversation or external transport.
Each trajectory has one sample during rest and twelve from minute 0 through
120 after rest. The 494 readings are repeated measurements.

Each of nine scenes runs at energy 0.965 and 0.250, with and without a
writing task. The same draft exists in both arms. All 18 pairs agree on
status, focus and scores to five decimals. Two additional controls with
a prior goal or a reminder stay quiet. In all 20 job runs the read-only
return view reports pending before its original deadline and expired at
minutes 90 and 120. The stored jobs, drafts and contact schedule stay
unchanged. No independent work is claimed.

The two fictional observations concern a flooded stage (p = 0.95) and
buds in a garden (p = 0.50). Starting curiosity is 0.75. In the high-energy
competition the following samples illustrate the crossover.

| Minutes after rest | Stage | Garden | Focus |
| ---: | ---: | ---: | --- |
| 0 | 0 | 0 | Quiet |
| 8 | 0.62626 | 0.30255 | Stage |
| 16 | 0.48525 | 0.46673 | Conflict |
| 19 | 0.41478 | 0.50276 | Garden |
| 32 | 0.20804 | 0.55473 | Garden |
| 90 | 0.04467 | 0.23400 | Quiet |

- Withdrawing only the emotional reading before the pause eliminates the
  early stage focus. The garden first leads at the eight-minute sample.
- With only the stage expectation, the last observed focus is at minute 24.
  With only the garden expectation, it is at minute 60. Lowering initial
  curiosity to 0.05 removes the garden-only focus.
- Two equally uncertain unmarked sources produce conflict without a winner
  at high energy. Low energy, day-old sources, memory without an open
  expectation and an empty history each leave focus unset throughout.

The order is a prediction of the proposed rule on constructed inputs.
It does not establish that Kristina independently opened an expectation,
wanted to return to a manuscript or decided to act. The next comparison
should keep these parameters fixed, use independently recorded histories
and score the next freely selected topic against recency alone.

See [First topic after rest](impulse-comparison.md) for the matched recency pilot and its limits.
