# When the author isn't sure

Stage 5 · 18 December 2026 · [Roadmap](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Previous experiment](event-views.md) · [Run the example](../examples/uncertainty.py)

The writer first says that her story is about coming home. She later says “мне кажется” and offers another reading. The second statement can be the current reading while retaining the author's qualification. A guess that the original contained three apple trees cannot replace either interpretation or prove a revision.

## Reading contract

Use the existing opt-in authoring path with memory routing enabled and `infer_authorship=True` on the delivered reply. The default path is unchanged. A host that calls `recall_meaning` or the meaning branch of `recall_authorship` can inspect the following evidence.

| Result | Host action |
| --- | --- |
| `candidate` | Resolve the returned source references in the local journal. Check delivery, observer and scope. Recheck `is_current` before use. Retain the wording and each qualification. |
| `unresolved` | The writer has questioned or withdrawn the interpretation without offering a replacement. Do not use an older view as current. No quotation or candidate is returned. |
| Any other status | No usable interpretation from this lookup. |

`Meaning.latest_confidence` and `previous_confidence` each describe how the writer expressed that particular reading. `stated` means no hedge was recognized. `tentative` marks an expressed reservation. `unmarked` indicates a legacy source without this evidence. A missing reference has no label. These categories do not measure correctness, certainty of retrieval or probability of truth.

A pause is indexed for one work in one relationship. A new reading after it can stand on its own. The prior reading remains in the source history but cannot cross the pause into the previous slot. A withdrawn source, invalid dependency or stale revision also cannot justify promoting an earlier interpretation. The opening and edit lookup uses its own index. No schema migration, backfill, model call, prompt injection or automatic delivery is involved.

## Measurement

[62 synthetic histories and verdicts by ID](experiments/2026-12-18-uncertainty.csv) · [819 previous questions](experiments/2026-12-18-uncertainty-history.csv)

Each new history contributes one question after 32 neutral messages, consolidation and a SQLite restart. The engine receives ordinary prose and the question. The annotations remain outside the replay. Each complete answer must recover the original, the exact latest reading and any expected predecessor, with the correct wording, order and both qualifications. A withdrawal requires an explicit `unresolved` response. A generic miss earns no credit. CSV indices start at zero. The baseline at `ca9e1dc` had no qualification fields, so its column counts matching source sequences alone.

| Series | Earlier sources | First attempt with labels or pause | After review |
| --- | ---: | ---: | ---: |
| DV · changes of mind, factual guesses, other speakers | 5/24 | 13/24 | 24/24 |
| BL · neighbouring works, withdrawal and renewal | 5/20 | 19/20 | 20/20 |
| DC · independent closing set | 3/18 | 14/18 | 16/18 |

Each first attempt used the rules frozen before examining that series. The three first attempts used different revisions. The final replay on known examples found 51 of 53 readings and all 9 required pauses. No older view was returned in place of a missing current view in that replay.

DV exposed missed earlier views under hedges. BL04 involved two inflections of a short subject. Matching stems still need another shared detail. On DC the first attempt missed two titles, returned an earlier reading as current in DC06 and failed to stop after a withdrawal in DC14. The corrected reader keeps the subject in the first sentence when the second evaluates it, and distinguishes an explicitly identified work from a purely implicit reference. DC03 and DC07 still miss because “Два этажа” and “Тёплый лёд” change form. A title mismatch does not authorize a guess from a nearby object.

## Regression check

An intermediate version required multiple details even for some explicit work references. That lost VX02.4 and VX14.3 and returned a past reading for FN01.1. The stricter implicit-reference check now applies only when the work is unnamed and no work noun was recognized. When a sentence starts with the author's evaluation, a predicate explaining its significance no longer supplies the action used to identify the work.

On 460 existing synthetic histories, 321 of 452 answerable questions now have complete evidence, up from 319. The two formerly partial readings, TV03.4 and TV08.3, recovered the tentative earlier statement. There were 131 misses, no wrong returns and no lost hits. No answers were returned on the 339 unsupported and 28 unrelated questions. The trace still contains three false openings and two mismatched general associations. The historical questions check source selection. They do not independently certify confidence labels.

These are narrow heuristics for Russian text. Indirect attribution, multiple clauses, unusual inflections and implicit withdrawals can still be missed. Missing a later view could leave an earlier view current. The next check should distinguish grammatical variants of a title from unrelated, nearly identical titles, including a case where both exist. Keep abstention available when evidence conflicts.
