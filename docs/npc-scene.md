# A playable scene for NPC integration

`examples/npc_scene.py` is a complete game scene built on the core alone: three NPCs, one
world, one SQLite file, one game clock and no LLM. It is the reference answer to "what does
my game have to send, and what does the core decide for me".

```bash
python examples/npc_scene.py          # scripted night; every claim is checked with assert
python examples/npc_scene.py --play   # drive the same scene by hand
```

The scripted run is deterministic: a `FixedClock`, host-supplied appraisals and opaque IDs
produce the same transcript on every machine. It runs in under a second and is covered by
`tests/test_npc_scene.py`.

## The boundary

| The game owns | The core owns |
| --- | --- |
| The map, the stock, the text of every line, each side effect | Mood and the twelve slow modes per character |
| Classifying an input event into an appraisal (`PERCEPTION`) | Learned outcome counts and their probabilities |
| Stable IDs for places, encounters, travellers and cues | Which goal is worth one step, and whether to wait |
| Executing a claimed command and reporting the receipt | Whether a character reaches out or stays silent, and why |
| The transport for a line, and the delivery receipt for its reservation | Budgeting one outreach attempt per reservation |
| The clock: a game hour per tick, an absolute tick per read | Which memories come to mind on an input or a heartbeat |

The core never writes to the world, never sends a message and never reads the game's prose.
`World.execute` is the only place the scene changes, and it runs exclusively on a top-level
`command` returned by a successful `claim_goal`.

## The cast

One character per `character_id`, one soul per character (`affect_scope`), one relationship
scope per story and player: `npc:<id>/story:stoneford/player:1`.

| NPC | Sheet | What it shows |
| --- | --- | --- |
| Mirel, innkeeper | `game_npc` template, `memory_neurons=True`, agreeable and conscientious | Demand learned from two confirmed asks; a hand-over gated on a confirmed identity |
| Bran, gate guard | low agreeableness, higher neuroticism, `memory_neurons` off (the default) | Acting on his own confirmed trouble; silence as `wants_space` after being threatened |
| Onyx, herbalist | open and curious, `memory_neurons=True` | A dream, sleep consolidation, and an intention that wakes at dawn with no input |

Every character runs on `clock="game"`, so `night_hours` refer to the game's night. The scene
passes `game_hour` on every ingest and heartbeat, and the absolute `memory_tick` with it.

## The acts

| Act | Core calls | Checked in the example |
| --- | --- | --- |
| 1 arrival | `ingest_message`, `observe_scene` | The same arrival produces different temperaments |
| 2 rooms | `open_expectation`, `resolve_expectation`, `consider_goals`, `claim_goal`, `record_goal_step` | Two confirmed asks raise the goal to two prepared rooms |
| 3 namesakes | `observe_scene(source="reported")`, `scene_memory` | A rumour stays a lead; one name maps to two identities; the planner waits |
| 4 identity | `observe_scene(source="confirmed", replaces=...)` | The wrong Val is refused; the corrected badge releases the letter |
| 5 gate | `resolve_expectation`, `consider_goals` | The guard bars the gate without being told to |
| 6 night | `heartbeat_tick`, `record_dream`, `run_sleep_consolidation`, `remember_intention` | Everyone is silent for `quiet_hours`; a plan is stored, not queued |
| 7 dawn | `heartbeat_tick(memory_tick=...)`, `claim_proactive_slot`, `record_assistant_reply`, `resolve_intention_memory` | `attention.mode="revisit"` with no input; the plan is held while a night line is unanswered, then given as an answer; the warm NPC speaks first under a confirmed reservation, the antagonized one does not |
| 8 restart | reopened SQLite, `clear_expectations` | Facts, beliefs and goal history survive; an erased NPC waits again |

## Reusing the harness

`Scene` is the adapter a real game needs, in about a hundred lines:

- `observe(npc, kind, text, facts=...)` — one inbound event, then at most one scene batch on it.
  Only the NPCs that were present receive it. Event IDs must stay unique per scope for the life of
  the save, so the counter lives in `World`, the game's own state, and not in the adapter.
- `promise` / `outcome` — a forecast, then the later observation that closes it. Silence is never
  a zero: the host must actually see the result.
- `pursue(npc)` — plan, claim one step, run it in the world, acknowledge, then look again with
  `effect_command_id`. It stops while a goal is `observing`: only a fresh inspection closes it.
- `reconcile(npc)` — before planning, close any step the world already applied. The journal is the
  host's durable action log, so a lost receipt is replayed by matching `active.command` against it;
  a step the world never applied is released with `executed=False`. An acknowledged step can only
  be inspected on a later tick.
- `beat(npc)` — one heartbeat per game hour. `speak` turns a `message` decision into a line, then
  closes the heartbeat's `reservation_id` with `confirm_proactive_delivery` once the line is on
  screen, or `cancel_proactive_slot` when the line is suppressed. A rendered line is this game's
  transport; recording the dialogue turn alone never confirms delivery.
- `speak_on_plan(npc)` — the host's own decision to speak, for instance because a recalled plan came
  back. It still needs a reservation through `claim_proactive_slot`, which checks the dialogue, the
  daily limit and the cooldown but deliberately not the clock: night and distance are the host's to
  check, so the helper reads `silence_reason` from a preview first. In act 7 the plan is held back
  with `awaiting_user_turn` while the character's night line is unanswered.
  The receipt for either path omits `affect_scope`: a reservation already carries the scope it was
  taken under, and the two paths take it differently.
- `answer(npc, line)` — a reply to something the player just said. Not outreach: no reservation, and
  the cooldown an inbound event opens does not apply to it.
- `report(npc)` — inspection only. A heartbeat is a working tick, so `look` uses `preview_proactive`
  plus a direct `recall_memory` and never moves the clock, the schedule or the emotional state.

## What a turn leaves behind

Player-authored text does not reach storage through `ingest_message`. The dialogue state keeps the
event ID, the revision and the timestamps; the text itself is hashed for idempotency. A reply is
different: `record_assistant_reply` extracts the question clauses of `reply_text` and stores them in
`pending_question.text`, up to 2000 characters, which is how the core later refuses to ask the same
thing twice. This scene's lines are static templates, so nothing a player wrote is persisted.

A game that builds a line out of player-authored content — a character name, a typed nickname, a
quoted request — puts that content into the relationship's dialogue state, where it survives
restarts. Keep such text out of lines that ask a question, or treat the dialogue state as holding
player data and erase it with the rest when that player asks: `erase_scope` covers one person's
scopes, while `clear_expectations` deliberately keeps receipts.

## Where the scene stops

The scene uses unregistered dialogue turns and classifies evidence through `observe_scene`
sources. For the provenance journal — an immutable original per event, several interpretations
and a separately verified outcome — see [memory sources](memory-sources.md) and the single-choice
scene in `examples/ferry.py`.

In a real loop, call `ingest_message` on player-visible input events rather than per frame, and
`heartbeat_tick` on a cadence the game controls (one game hour here). Shared mood across several
players is `affect_scope`; everything a character witnessed stays in that relationship's scope.
