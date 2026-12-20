# Linking creative memories across revisions

[Stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Python interface](authoring.md) · Offline experiment · 18 December 2026

A writer changes a detail, retitles the piece, or makes both changes at once. The goal is to recover her actual opening statement alongside a later revision of that same work. A successful match is a hypothesis about two delivered messages. It cannot update a witnessed revision, verify the manuscript or decide what the writer should say.

## Matching

1. Preserve exact titles and the existing unique case-ending fallback. Do not attach an unfamiliar title to an existing draft on similarity alone. For untitled text, retain the direct subject lookup and the short-range rule described in the interface.
2. On creation, index up to 16 distinct detail fingerprints alongside the previous subject cues. They are hashes scoped to the relationship. The fingerprints use longer stems than the four-letter subject cues, filter common words and some verb endings, and ignore digits. Subsequent recollections, interpretations, edits and dreams cannot expand this list.
3. On competing topic matches, an omitted theme or a rename that only supplies the new title, compare the distinct details with original drafts. Require at least two matches and a lead of at least two over any runner-up. A tie, a near tie or more than eight candidate drafts blocks selection. Recency never breaks a tie. A conflicting explicit theme blocks a fallback, with a narrow exception for a reference to part of a text whose subject also appeared in the draft.
4. Recognize a supported direction such as «Я переименовала рассказ „Дорога“ в „Дальний берег“». A rename is itself an edit. The new name is indexed on that statement, pointing back to the opening. An occupied name records a conflict to prevent subsequent edits from silently switching works. Further edits under the new name record their dependency on the rename. Chaining a second rename through an alias is unsupported.
5. At read time, validate the original, any intermediate rename and the later edit. Validate the source receipt, author, relationship, active interpretations and time order. The host must resolve all returned references in its own journal, including any intermediate rename, and recheck the revision before using the result. Withdrawing the intermediate interpretation disables dependent edits even under the old title.

The rules remain opt-in. Only newly staged replies carry the extra hints. Replaying into an empty test scope is required to compare historical data. Stored fingerprints and conflict markers are conservative and can cause abstention after withdrawal. There is no new table, provider call or application integration.

## Evaluation protocol

The baseline is commit `2455500`. We gave the same synthetic strings and questions to both versions. Each question starts in an empty relationship. We added 32 neutral messages after the author statements, consolidated memory, restarted SQLite and resolved the returned references against the original receipts. The scorer separately checked the exact quotation, the expected opening index, a later real edit of the same work, and the edit's recorded basis. It did not supply authoring labels to the recognizer. No language model generated answers.

The [replay table](experiments/2026-12-18-associations.csv) has one row per question. Indices start at zero. A hit requires both endpoints. A miss means that a pair was available but the reader withheld it. An incorrect pair is a separate error. Negative questions have no valid pair. The 28 out-of-scope questions are excluded from both denominators. Multiple questions on a single history are related observations.

### First exposure to each panel

| Panel | Histories | Available | Baseline hits | Candidate hits | Candidate wrong | Correct abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UA, RN and NB | 48 | 56 | 10 | 21 | 1 | 28/28 |
| RD and RS, reader questions | 28 | 28 | 8 | 15 | 1 | 16/16 |

The first panel includes questions written from the writer's own perspective, such as asking for “my draft”. This conflicts with the reader role. Its raw results are retained for diagnosis. No wording was silently replaced. We used a separate panel of 44 reader questions after correcting NB11. Baseline and candidate both made the same single attribution error in each panel at first exposure.

- **NB11.** A character wove a plan from memory. The system mistook that detail for the writer recalling an old story, then merged two works. The recognizer now separates a declaration of a new work from a character acting from memory. For a clear “replace X with Y” it excludes the replacement from the cues for the predecessor.
- **RD04.** The author finished another miniature about a museum. One concerned a storm, the other a fire. The missing second creation made the first look unique. The subsequent fix recognizes an explicit declaration of printing another work and allows the two drafts to compete.

The experiment archive preserves first-run outputs, patches to reproduce both intermediate versions, the locked inputs, and the final replay. The final replay is a regression comparison on known data. A future evaluation should keep both the input and the rules untouched until reporting.

### Replay of the final implementation

| Panel | Questions | Baseline hits | Final hits | Withheld available pairs | Wrong pairs returned | Correct abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 188 | 188 | 62/107 | 71/107 | 36 | 0 | 53/53 |
| Q | 12 | 3/4 | 3/4 | 1 | 0 | 8/8 |
| UA, RN and NB | 84 | 10/56 | 20/56 | 36 | 0 | 28/28 |
| RD and RS | 44 | 8/28 | 15/28 | 13 | 0 | 16/16 |
| All panels | 328 | 83/195 | 109/195 | 86 | 0 | 105/105 |

The first row also contains 28 unrelated questions. All 83 previous hits are preserved. Nine of the thirteen previously lost pairs are recovered. Both weavers are correctly identified. The fire question now returns ambiguous, while the storm question returns the right work. RD09 resolves both names of the same story despite the changed ending. No wrong pair appeared in the final replay. This is a measured result on the inspected corpus, not a guarantee. The system still misses implicit references and has limited coverage for untitled works. The reader panel is small and the final revision has yet to face new data. Keep the feature offline.
