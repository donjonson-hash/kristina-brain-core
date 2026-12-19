# Personal convictions from self-reported experience

[Stage 5, issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Earlier work on stated reasons](reading-change.md) · [42 synthetic histories](experiments/2026-12-19-convictions.json) · [Replay](../examples/convictions.py)

A writer can act against her own principle, recognize the discrepancy and keep the principle. She can also report new experiences that call the principle into question. This offline pilot distinguishes those cases and keeps a checkable history of the underlying statements.

## Interface

Enable memory routing in an isolated profile. Pass `infer_convictions=True` to `record_assistant_reply` and record each source through the normal receipt-backed `record_memory_source` path. The flag defaults to false. Call `discover_convictions(brain, scope_id, observer_id=...)` from `kristina_brain.convictions`. No proposition, expected polarity or example index is supplied to discovery.

The host resolves each item's current statement and history against its own authorized journal. A history step contains the statement, the experience, its role and the resulting state. The experience may be in the same delivery or a separate, earlier report. Check every reference including the separate source. Call `await report.is_current(brain, scope_id)` before use. A missing current source means that no position should be asserted. An empty result may also reflect an unsupported construction. The lookup is read-only.

## What counts

The reader looks for a narrowly expressed Russian personal experience followed by an explicit conclusion, or a conclusion that names its earlier cause. For example, “Я вернула соседу кошелёк. Я поняла, что доверие требует честности.” A separate episode is eligible only when a unique prior scoped report matches. This can include an episode already indexed by the earlier reading-change experiment. The personal conclusion must be registered with the new flag. There is no automatic reinterpretation of old chats.

The reader compares the whole normalized proposition, handling a single direct predicate negation. The key can group different introductory phrases but does not infer general beliefs from unlabelled behavior. Each accepted episode must supply a distinct fingerprint and delivery. A second unordered fingerprint can veto word-order repeats. This filter cannot prove real-world independence. Two genuine events described alike can collapse, and a paraphrase may escape the filter. Creative acts can count as reported experiences of writing. Fictional scenes, hypotheticals and quoted opinions are excluded by provenance and narrow language filters.

## Transition rules for this pilot

| Evidence in delivery order | State | What can be returned |
| --- | --- | --- |
| Only one qualifying example or no stable run yet | insufficient | History only |
| Two consecutive distinct examples with the same conclusion | supported | Latest qualifying statement |
| One subsequent contrary conclusion | contested | Both sides retained, current withheld |
| Two consecutive contrary conclusions | revised | New position with the older evidence preserved |
| An explicit admission of acting against an established principle | unchanged | Conflict is recorded without a vote |
| Explicit withdrawal of the current position | withdrawn | History remains. Prior episodes cannot be replayed to reactivate it |

The two-example rule is an experimental choice, with no probability interpretation. A contested position needs another consistent pair before a current view is returned. Further reversals are possible. Only a targeted withdrawal affects the current side. When an interpretation is invalidated or a scope cleared, affected sources cease to support discovery. The reader pages through all indexed entries for the observer. A new dialogue turn or a changed memory revision invalidates the earlier report. Private cues contain scoped hashes, tags and opaque references. No new table, prompt, autonomous action, prediction weight or goal is introduced. The existing expectation counts still describe observed predictive outcomes.

## Evaluation on 19 December 2026

Run `python examples/convictions.py` and `python -m pytest -q tests/test_convictions.py` from an installed checkout. Each history was followed by 32 neutral messages, sleep consolidation and a SQLite restart. A match requires the expected state and the exact positive and negative source positions. The fixture uses one-based indices. The first run for each independent synthetic panel preceded inspection of its texts. Rules were adjusted between panels.

| Panel | First run | After review |
| --- | ---: | ---: |
| B | 13/18 | 18/18 |
| K | 9/12 | 12/12 |
| F | 8/12 | 12/12 |

Panel F exposed missed actions introduced by time or manner phrases, and confusion between an act of invention and an invented event. In F12 an earlier missed source changed the classification from revision to initial support. The final 42 matches are replays of known material. They include 11 supported, 11 insufficient, 10 contested and 10 revised cases. Earlier reading and authorship replays retained all 973 outputs with the pilot enabled, including previous misses. Additional tests cover admitting a conflicting action, reversing the direction of withdrawal, duplicated delivery, scope separation, disabled routing, loss of an earlier source and unchanged forecasts and goals.

The next independent question is whether an author has *qualified* a principle by naming an exception. A qualification may preserve the earlier value and restrict where it applies. The current reader can withhold a conclusion but has no general mechanism for representing its conditions.
