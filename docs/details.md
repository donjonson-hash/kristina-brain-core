# Associating memories through a concrete detail

[Stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · 18 December 2026 · Offline experiment

## Following an episode

Run `PYTHONPATH=src python examples/detail_recall.py` in the test environment. A pastry at a fair leads to a napkin, a notebook and the writer's decision to share her music. The question supplies only the pastry. After 32 intervening messages, consolidation and a SQLite restart, the host resolves three delivered statements. Withdrawing the middle association invalidates the earlier result and leaves just the first statement on the next read. This demonstration is separate from the writing benchmark below.

- Opt in with the profile's `memory_routing` and the per-reply `infer_episode=True`. Register a delivered statement with its receipt through the existing provenance API. No database change or backfill. Only the Python caller opts in.
- The [reader](../src/kristina_brain/detail_recall.py) handles a narrow Russian recall question about a phrase. It retains up to 16 scope-bound fingerprints of ordered word pairs per turn. A single word cannot seed retrieval. A preposition such as «с» is part of the key. Fingerprints support matching and do not protect against guessing a short phrase.
- Eligibility requires the observer's own delivered statement with active episodic, autobiographical and associative interpretations. A dream, hypothetical, fictional source or witnessed work revision is ineligible. Textual dream and writing filters are deliberately conservative. For example, «набросала мелодию» can be rejected as creative writing. The host remains responsible for source types.
- Zero matches yield no sources. Duplicate active seeds or a truncated shortlist yield `ambiguous`. Each additional step must share a different phrase and have one eligible neighbour. A fork or truncated neighbourhood stops expansion. Up to three sources must fit within four dialogue revisions and two hours, with timestamps consistent with revision order.
- Resolve every reference in the same relationship's journal. Check `await view.is_current(brain, scope_id)` immediately before use. If a source fails to resolve or the revision has changed, discard the whole result. The reader returns candidate statements. It cannot establish that the narrated events occurred.

[Integration tests](../tests/test_detail_recall.py) cover isolation, restart, reset, matching phrases in distinct episodes, source type, withdrawal, weak queries, forks and time gaps. Two close statements can still reuse the same words accidentally. No precision estimate for general episode retrieval follows from one example.

## Finding a revision by another detail

The [writing reader](viewpoint.md) has its own opt-in path. For untitled work it compares candidate originals before relying on a short subject prefix. It uses longer stems and considers a modifier with the noun it qualifies. A shifted focus needs multiple details including a distinguishing one. An incidental setting in a separate sentence receives less weight. Opposing details normally block the inference. Explicit replacements may describe an object newly borrowed from another story. A uniquely named actor can also disambiguate a question when that actor is the declared topic. Titles and explicit renames keep their separate lookup.

The original code for comparison is `838f4e1`. Only the text and question enter the engine. Each synthetic query runs in isolation, with 32 neutral turns, consolidation and a restart. A hit requires the original plus an indexed edit of the same work, or the expected personal interpretation. A negative control requires no pair. Multiple questions about a single story are correlated. There were no model calls or live conversations in these trials.

[Question-level results](experiments/2026-12-18-details.csv) use zero-based indices. The columns `before`, `trial` and `after` describe the previous reader, the first implementation and the revised reader. PQ was reserved for the revised reader, so its trial column is empty. The step columns record the first point at which a supported answer was lost.

| Panel | Previous hits | Trial hits | Revised hits | Wrong pairs, previous → revised |
| --- | ---: | ---: | ---: | ---: |
| Known, 567 questions | 205/332 | 215/332 | 215/332 | 0 → 0 |
| UQ, changed focus | 10/16 | 11/16 | 11/16 | 0 → 0 |
| CZ, competing details | 9/12 | 8/12 | 12/12 | 4 → 0 |
| Reserved PQ, edits | 5/10 | — | 5/10 | 0 → 0 |
| Reserved PQ, personal meaning | 3/10 | — | 3/10 | 0 → 0 |

UQ and CZ first ran together after the initial implementation was fixed. The gain on UQ was offset by a loss on CZ. Both readers returned four wrong pairs. Three were on negative questions and one on an answerable question. In CZ07, the scene's addressee displaced the actual protagonist. In CZ09, a legend went unrecognized and three questions reached a neighbouring essay. The revised reader uses the stated genre only with independent distinguishing evidence when resolving competing untitled works. It also recognizes an unnamed legend and separates a missing title from a denial of authorship. The revised UQ and CZ counts are retests on known material.

The final PQ panel was independently prepared and held back until the changes were fixed. Each story has two original works. One is edited and the writer changes her view of the other. Both readers returned 8 correct pairs out of 20 possible, declined all 20 unsupported requests and missed 12. Six misses were caused by an absent link to the original. **No gain on this independent panel.** In particular, the improved cumulative count is not evidence of improved generalization.

In the combined replay of 675 questions over 424 synthetic histories, the revised reader returned 246 of 380 possible pairs, up from 232. It declined all 267 negative controls and all 28 unrelated requests. None of the earlier hits were lost. There are still 134 missed answers and four spurious creation classifications. Two general references in the known panel still disagree with the annotation without producing a wrong returned pair. Next, inspect how a writer refers to the same event when explaining a changed opinion and how to keep the two works distinct. Keep both paths opt-in.

See [changes in how the writer understands an action](event-views.md) for the next experiment.
