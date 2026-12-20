# Why a writer changed her reading

[Stage 5, issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Earlier readings](uncertainty.md) · [Title identity](title-cases.md) · [Synthetic cases](experiments/2026-12-19-reading-change.json)

The writer initially interprets a river crossing as fear of a journey. She reports meeting an old ferryman. Later she calls the same story an expression of trust and explicitly attributes the new reading to meeting him. Four source references make that explanation inspectable. They establish what the author reported. No external event or psychological cause is independently established.

## Offline contract

Enable memory routing and opt in with `infer_reading_change=True` on delivered replies throughout the replay. This flag implies authorship inference. Keep host receipts in the same relationship. Register each source using the ordinary memory journal. Existing records are never silently backfilled. The example runs from an installed checkout with `python examples/reading_change.py`.

Call `kristina_brain.reading_change.recall_reading_change` with the engine, scope, observer ID and a Russian question about why a named work changed meaning. The combined `recall_authorship` router recognizes these questions as well. A successful ReadingChange supplies first, previous, experience and latest, with via if a rename is involved. The caller must resolve every reference in its own authorized journal and recheck is_current before use. Keep the wording, attribution and qualifications from the journal. Otherwise withhold the explanation. A separate recall_meaning query can still recover a reading without an explanation.

## Evidence boundaries

- A reported experience must be a delivered first-person statement, separate from both readings. Its dialogue revision and timestamp must lie between them. Dreams, guesses, explicit negation, plans and quoted assertions are excluded by source and text filters.
- Only explicit Russian causal constructions are considered. A time marker alone is insufficient. The event key hashes an ordered clause within its scope. The matcher retains direction, numbers and participant order, with limited inflection handling and a few nominal paraphrases.
- The latest reading links to its original through the unchanged creative basis. A separate private cue references the experience. Matching occurs in the same source transaction. A duplicated match or an incomplete shortlist blocks selection. Later retrieval rechecks source types, observer, order, active interpretations and revision. Withdrawing an episode blocks that explanation without erasing the reading.
- There is no prose in the new cues. No model, new database table, training update, personality change or external delivery is involved. The feature is off by default.

## What the experiment tests

Each history runs in a fresh SQLite database. A further 32 neutral messages, consolidation and restart precede the question. Positive cases require all four original quotations in the expected roles. Negative cases require a withheld answer. A routing pass is counted separately. Fixture indices start at 1. Each new panel was prepared separately and inspected only after its first run.

| Series | First run | Final replay |
| --- | --- | --- |
| C · 24 | 4 exact chains, 10 correct abstentions, 8 misses, 1 pass, 1 wrong | 11 exact, 12 abstentions, 1 miss |
| R · 16 | 5 exact chains, 8 correct abstentions, 3 misses | 8 exact, 8 abstentions |
| Z · 12 held out until freeze | 6 exact chains and 6 correct abstentions | same frozen run |

C23 initially reused the explanation of a prior interpretation. The final sentence expressed a new opinion but also said the author did not know why it changed. The reader now treats those as distinct assertions. In the next panel, handling a manuscript and the nominal forms of finding and meeting exposed further misses. The last panel was run without further tuning.

The combined 25/26 supported and 26/26 unsupported outcomes include cases used for development. C08 remains unresolved by the matcher. Hearing a musician in a passageway and later describing a meeting with him are compatible, but the second statement introduces an interaction the first does not establish. The reader withholds the link. On 921 prior questions (819 + 62 + 40), the final run with the new flag reproduced every field of the previous replay, including intermediate associations. That preserves earlier misses too.

## Limits

The matcher has no general semantic equivalence test. A change in wording can look like a change in interpretation. Unusual paraphrases, delayed explanations in separate messages, additional speakers, a later retraction expressed without a recognizable reference, and implicit motives need separate checks. Before any live use, test withdrawals of the explanation alone and distinguish an explicitly stated reason from a tentative one. Evidence here is synthetic. No real chats were processed.
