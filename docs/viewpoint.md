# From a new work to a change of mind

[Stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · 18 December 2026 · Offline Russian-language reader

The author may write about someone else's belongings or describe a dream inside a story. The reader now looks for an explicit statement of authorship before the plot begins. The full original still supplies the details used to distinguish works. A short follow-up without a title or genre needs a recent active original in the same relationship. An imagined act of writing is still ineligible.

A change of attitude can use the same verb as a textual edit. The reader checks the object of that verb. A first-person shift expressed in one message keeps one source, even if it contrasts an earlier and a current view. The earlier view can only be returned separately if it has its own evidence. Reading aloud, a change of venue or a typo is insufficient to establish a shift. The [reader contract](meaning.md) is unchanged. These language rules are fallible and disabled by default.

## Evaluation

The [offline example](../examples/authoring.py) exposes a per-turn `indexed` flag alongside the inferred kind and basis. This checks whether the original, edit or personal interpretation received its lookup key at registration. A general reference to a work can exist without such a key. The engine never sees the labels. Each question runs in isolation after 32 neutral messages, consolidation and a SQLite restart. Baseline code is `47d84d8` with the same measurement-only driver. The baseline matched every previously recorded result on the 439 earlier questions.

[Per-question comparison](experiments/2026-12-18-perspective-final.csv) uses zero-based indices. `before` and `after` refer to the baseline and final algorithms. `trial` is the intermediate result before inspecting the PV and NW panels. It is blank for the final VX panel. For each missed answer the first missing stage is recorded.

| Stage | Meaning |
| --- | --- |
| creation | The original was not registered as a new work. |
| event | The correction or change of view was not recognized as such. |
| association | The event was recognized but lacked the correct link to its original. |
| attribution | A general link was present without the corresponding lookup key. |
| read | The key was present but the reader returned no pair. |

A hit requires the exact original and a linked edit of the same work, or the exact expected interpretation with its original. Any additional earlier interpretation returned must also be supported by the same work. Negative controls require no returned pair. The earlier corpus also includes 28 unrelated questions. Creation counts use each story once. Multiple questions about a story are correlated.

## What changed on unseen stories

All 567 questions concern synthetic dialogues. The 439 older questions were already known. The first new panel, PV and NW, separated questions about interpretations from questions about edits. An intermediate version gained one hit across these 64 questions. One earlier hit was lost. In both versions a change of attitude in PV05 was indexed as an edit, although the question did not exercise that index. We corrected the object of the verb and how we interpret a statement about the past within a current view.

The second new panel, VX, asked both kinds of question about each work. Each of its 16 stories contains two works. One gets an edit and the other a new interpretation. This is a more demanding test of whether the two kinds of retrieval interfere. All panels were supplied independently of the implementation. The VX inputs and the source were fixed before inspecting VX answers.

| Panel and question | Baseline hits | First exposure | False returns on first exposure | Correct abstentions on first exposure |
| --- | ---: | ---: | ---: | ---: |
| PV and NW, text | 8/16 | 8/16 | 0 | 16/16 |
| PV and NW, meaning | 9/16 | 10/16 | 0 | 16/16 |
| VX, text | 5/16 | 4/16 | 2 | 14/16 |
| VX, meaning | 3/16 | 6/16 | 1 | 15/16 |

On VX, the new reader returned 10 supported pairs out of 32, up from 8. It missed 22 available answers and returned 3 wrong pairs on 32 negative controls, down from 4. It lost one previous hit on an original followed by the writer's stated intention. This is insufficient evidence for production. In the CSV, `frozen` records the version tested on VX. It already includes changes made after the PV and NW trial.

## Regression check after VX

The last correction distinguishes a changed interpretation of a character from an edit to a clue. It also handles a past statement of intention following an actual creation. All the panels below had been inspected before this correction. The results measure regression coverage, not generalization.

| Inspected questions | Before | After | Correct abstentions after |
| --- | ---: | ---: | ---: |
| Earlier 439, text | 137/251 | 149/251 | 133/133 |
| Earlier 439, meaning | 11/17 | 17/17 | 10/10 |
| PV and NW, text | 8/16 | 11/16 | 16/16 |
| PV and NW, meaning | 9/16 | 15/16 | 16/16 |
| VX, text | 5/16 | 5/16 | 16/16 |
| VX, meaning | 3/16 | 8/16 | 16/16 |

The three false returns on VX03.2, VX06.4 and VX12.4 became abstentions. No baseline hits were lost on the final replay. Across 386 stories the creation classifier recognized 490 of 522 annotated original statements, up from 459. It also misclassified two statements as creations, down from five. No linked edit or interpretation had a wrong type or work in the final replay. Two general references still disagreed with the labels. A general reference is not itself usable as an edit or a personal interpretation.

Of 332 answerable questions, 205 returned supported pairs and 127 were missed. Registration accounted for 96 misses, including 49 failures to associate an event with its original, 26 failures to identify the event, 19 missed originals and two missing eligibility keys. For the remaining 31, reading failed despite the expected key being present. Next, test associations when a writer refers to an untitled work using a different detail. Use another independent panel before considering a pilot. No production configuration was changed.

See [recall by a concrete detail](details.md) for the follow-up experiment on untitled works and episode retrieval.
