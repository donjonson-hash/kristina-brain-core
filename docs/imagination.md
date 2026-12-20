# Cognitive Sandbox · a quiet association

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) ·
[Offline replay](../examples/imagination.py) · [Sandbox results](sandbox-probe.md) · [Thought continuity](thought-continuity.md) · [Prospective experiment](dream-experiment.md)

A story fragment can resurface during a pause. It may connect to an earlier
wish, a habit, a hypothesis or nothing at all. Only a separately verified
first-person statement can supply the optional wish in this preview.
There is no rule requiring the speaker to want the scene, pursue it or
explain it. A new wish expressed by a language model is a separate research
question.

## Run one opportunity

```python
from kristina_brain.imagination import Budget, preview_imagination

view = await preview_imagination(
    brain, scope_id, observer_id="writer", seed=69,
    budget=Budget(branches=3, depth=3, steps=8, milliseconds=1500),
)
if view.status == "imagined" and await view.is_current(brain, scope_id, observer_id="writer"):
    # Private host processing only. Discarding the whole view is valid.
    branch_count = len(view.branches)
```

The host schedules this opt-in Python call. It can run without any incoming
event. No automatic heartbeat, language model, prompt, transport, intent
queue, sleep consolidation or database write runs here. The returned
references are private. Resolve them only under the original scope and
observer, using the engine session that created the view. Recheck revisions
after slow work and discard a stale result. A fresh engine or a restart
requires a new preview even when all identifiers and revisions match.
The result grants no authority to deliver, learn or record a fact.

- The existing snapshot store pins one database version. A private engine
  projects the profile, emotional state and modes at a single clock time.
  Memory routing must be enabled. Ownership is checked before recall.
- With no explicit cue the engine asks UnifiedMemory for creative,
  emotional and prospective associations and allows scene context. This
  is an internal retrieval policy. It supplies no particular story topic.
  Passing explicit cues is a directed exercise. The ordinary attention
  rules can surface an active goal. A goal alone does not establish a wish.
- Only attributed, active references after reset and at or before the
  snapshot time can enter a branch. Fiction, night dreams, statements,
  reports and hypotheses retain their original kinds. Synthetic inputs
  are excluded. A branch always has origin `imagination`.
- For optional links, put matching opaque labels such as `theme.story`
  in the original sources' memory cues. One label creates a possible
  association, never a causal claim. The host's labels shape the experiment.
  Source text stays in its original journal. Shared labels cannot link
  different scopes. No old source needs to be rewritten.
- To test an existing aspiration, pass an `AspirationContext` containing
  the partner, context, practice and complete practice decision history.
  [Stage 14](self-model.md) checks the recorded words via their delivery
  cues. Only a still active wish whose own source occurs in a selected
  branch can appear in `view.wish`. This evidence applies to the practice
  alone. It cannot be attributed to every object in a branch. An absent
  wish means there was no such match in this preview.
- After the snapshot closes, a seeded traversal can produce multiple
  alternative paths over immutable references. A single reference can
  resurface alone. Equal sets of sources count once. Nothing from one
  branch is written to another branch or the original world. The same
  build, snapshot, time, options and seed reproduce the selection when
  the deadline is sufficient.

## Resource limits

The upper bounds are eight branches, four fragments per path, sixteen
steps and five seconds. The initial attention read returns at most 16
entries. Each further attention read and each path expansion costs one
step. The optional stage 14 verification reads its full journal and is
subject to the overall cooperative timeout. Steps do not count individual
SQL queries. There are zero model tokens in this stage.

Economy mode limits a run to one branch, two levels and four steps. Reflex
and torpor return quiet. The energy projection never charges the live actor.
A zero budget or a set stop event yields `stopped`. Timeouts discard partial
work. External task cancellation propagates. An empty or exhausted source
pool may yield `quiet`. These statuses are independent of the decision to
contact somebody.

## Paired control

Run `python examples/imagination.py` in an installed checkout. The two
synthetic SQLite journals contain the same fictional lemon in a cup.
Both have a second delivered line on the same theme. One line expresses a
wish to learn to read aloud while writing a story. The other describes
an existing habit. Two simulated days later, after restart, neither receives
a message or a topic cue.

Both runs link the same source IDs. Only the first has an active wish.
After explicit withdrawal the story can still surface. The factual probe
about the lemon remains unknown in both runs. No generated text or new
desire is involved. The game branch comparison, automatic scheduling and
live application adapters remain separate work.
