# Initiative after rest · #69

**What can the engine do if nobody asks the character a question?** This
experiment observes the ordinary heartbeat. It does not offer choices,
send a message, trigger a writing job or call a language model.

## Protocol

Run `python examples/initiative_after_rest.py` with the package installed.
The [recorded output](experiments/2026-12-20-initiative.json) comes from
the isolated Python 3.12 SQLite runner on the #85 base
`ad466e334447d668fd6823d1e8649e373ab2f758` with the observer in this change.
All inputs are fictional. The example fixes the companion pack to Stockholm,
Russian, slow modes on, adaptive learning off, and an outreach threshold
of 0.48. It enables memory routing, homeostatic decisions, daytime recovery
and voluntary return. This reproduces selected Kristina Affection defaults
plus research flags. The running companion and its private data are outside
the experiment. No deployment configuration is read.

Each of 12 independent databases has one planned writing task linked by
artifact ID, its original draft, a two-hour task deadline and a 30-minute
break. Time starts at 10:00 UTC. After one check inside the break at minute
29 there are 13 checks at minutes 30, 35, …, 90. A trajectory is one unit.
The checks are repeated measurements, not independent choices.

| Condition | Trajectories | Observations in the hour after the break |
| --- | ---: | --- |
| Theatre and a prior promise, or a neutral flower calendar, each at 0.965 and 0.250 energy | 4 | 52 idle attention readings and no message proposal |
| Same four, lowering only the outreach threshold to 0.05 | 4 | The two higher-energy trajectories each proposed a message at all 13 checks |
| An established writing goal, both energies | 2 | The exact goal surfaced immediately and stayed visible for all 13 checks |
| A reminder scheduled before the pause for minute 45, both energies | 2 | It first appeared 15 minutes after the break, then remained visible |

At every one of the 156 post-break checks the original job stayed pending.
No task was claimed and no draft changed. The four theatre runs preserved
the open promise. No outreach slots were spent. The low-threshold result
represents two recurring signals, with zero deliveries. An exception fails
the run. It is never converted into silence, abstention or deferral.

## Where the chain stops

The existing automatic memory route can surface an active goal or an
eligible reminder. Both are prior inputs. The contact policy selects
message or none. The [return gate](return-to-work.md) waits for a fresh
choice on this job. Neither attention nor contact issues that choice.
The observer introduces no new producer. Thus zero observed starts are a
structural result. A preference for waiting cannot be inferred from this run.

## Evidence for a future producer

- Use `start_window` during the pause, before a decision is visible. Keep its
  private window in the host. Use an isolated single-task scope. The observer
  fails closed if the job or draft drops out of the latest 100 records.
- `inspect_window` takes a consistent snapshot without advancing state.
  `observe_tick` runs a normal heartbeat with no cues and no send reservation,
  then inspects the state. Do not call it in addition to a live heartbeat.
  Only the single-writer simulation treats these as one sampling step.
- An independent actor would have to identify the original job before
  committing its own choice. The existing question path always records
  prompted. Direct decisions default to unknown. A trusted producer must
  declare the origin at commit time. This is a provenance assertion. It
  cannot prove the absence of unreported prompts. Never infer independent
  origin from a timer, a model's prose, a score or a missing log.
- Retain the original ready ticket, running claim and saved artifact as a
  private `WorkTrace`. Finish the job with the artifact ID in its result.
  The observer checks the versions, scope, turn, original job, deadlines,
  receipt order and changed persisted excerpt against that trace. Only a
  first independent decision after a naturally elapsed break can qualify.
  Any new dialogue, a registered reminder for this job or a prior decision
  disqualifies it. This conservative rule intentionally misses some returns.
- Summarize only one window in chronological order. Keep failed runs apart.
  The checked-in report contains aggregate counts without private prose.
  The synthetic positive and negative receipt tests are outside the study.

The next behavioral experiment needs an independently instrumented actor
with an existing internal activity loop, a matched no-task control and
an audited prompt history. Keep the observation cadence independent of
that loop. A scheduled instruction to finish a draft belongs to the prompted
condition. No automatic permission to work follows from this research.

See [Internal impulses](internal-impulse.md) for the separate read-only competition between unresolved observations.
