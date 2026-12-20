# Story events and the writer's own interpretations

[Stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · 18 December 2026 · Russian-language offline experiment

Suppose the writer first described two cups, changed the text to twelve, later remembered twenty-three, and then said the story was about learning to belong. A question about the first draft and a question about what it means to her need different evidence. Neither answer can be established by counting mentions of a number.

The [next evaluation](viewpoint.md) measures how many failures occur at registration, attribution and retrieval.

## Calling the reader

Use the existing [opt-in reply and delivery flow](authoring.md) and an isolated test scope. No setting changes on existing profiles. After verifying the reader's authority for that relationship, call the Python reader with the actual question.

```python
from kristina_brain.authoring import Meaning, recall_authorship

view = await recall_authorship(brain, scope, observer_id=writer, question=question)
if view.status == "candidate":
    refs = [view.first, view.via]
    if isinstance(view, Meaning):
        refs.extend((view.previous, view.latest))
    else:
        refs.append(view.edit)
    records = [resolve_exact(ref) for ref in refs if ref is not None]
    if all(records) and await view.is_current(brain, scope):
        inspect_locally(records)
```

The two callbacks are host responsibilities. Authenticate the scope, check current input and visibility, resolve exact messages, verify speaker, time and delivery receipt, and reject any stale or missing reference. The [executable example](../examples/authoring.py) runs both questions after consolidation and a SQLite restart. Callers can still use the narrower `recall_opening` and `recall_meaning` functions.

## Evidence boundaries

- A `Meaning` candidate requires the original creation and a later personal interpretation from this writer. It does not require an edit. The latest and optional previous interpretations are distinct delivered statements, never fabricated summaries. The service makes no claim to know an unspoken belief. Original statements remain unchanged.
- The existing registration transaction stores a private index key on an eligible reinterpretation. Plans, attributed speech, dreams, guesses and recollections have exclusion rules. These rules are heuristic. A creative reading by itself cannot be used to modify a witnessed work or trigger delivery.
- When a rename connects a statement to the original, that evidence must remain active. A withdrawn latest interpretation blocks the answer. A withdrawn previous one hides the earlier comparison. Neither case causes a search past the withdrawal. Reset and cross-relationship access checks are shared with the opening reader.
- Event cues consist of up to four scoped fingerprints for the actor, action, item and setting. They supplement the [earlier lookup](associations.md) when a title is absent. A role can only match the same role on an original. Repeated words do not add votes. The index contains no new prose. Hashing limits direct storage of text but is not anonymization.
- The Russian rules use word order, common endings, prepositions and limited word lists. They can miss pronouns, passive voice, irregular inflections and actions spread across several sentences. Older records have no newly inferred role or interpretation keys. Use a fresh scope to replay a known history.

## How the rules were tested

The [question-level results](experiments/2026-12-18-meaning.csv) cover 439 questions on 338 synthetic histories. The baseline is `ab2a854`. The engine receives only the writer's lines and the reader's question. Labels are used for scoring only. Each replay adds 32 intervening messages, consolidates memory, closes SQLite and reopens it before reading. This measures retrieval of sources, not quality of generated replies. There were no live chats, model calls or changes to Affection.

| Questions | Baseline | First trial | Final | Correct abstentions in final |
| --- | ---: | ---: | ---: | ---: |
| Previously inspected, 348 | 117/207 | 123/207 | 125/207 | 113/113 |
| Actors and settings, 48 | 3/32 | 3/32 | 8/32 | 16/16 |
| Writer's meaning, 19 | unavailable | 9/13 | 10/13 | 6/6 |
| Held out, revisions, 16 | 2/12 | — | 4/12 | 4/4 |
| Held out, meaning, 8 | unavailable | — | 1/4 | 4/4 |

The earlier 348 also include 28 unrelated questions. The 20 EC questions are part of those 348. All 12 available EC pairs were recovered, up from 8. The first trial on 67 new questions misattributed one lesson to the learner in AC05.1, as did the baseline. After inspecting misses we changed the rules for direction, competing details and speech attribution. The first 415 questions are therefore regression data. No prior hit was lost and no incorrect pair was returned in the final replay. This does not establish accuracy in ordinary dialogue.

Only the last 24 questions (VF, 12 histories) were withheld until the final rules were frozen. Of eight missed revisions, four originals were not classified as creations, one edit lacked the expected link and three links existed but the reader missed them. Of three missed interpretations, two were classified as recollections. One had a general link to the right draft but lacked the personal attribution needed to return it. The eight negative cases all withheld an answer. Five successful retrievals out of 16 available are insufficient for live use.

### Reading the CSV

Indices are zero-based within a history. A revision hit requires the verbatim original and a later edit linked to it in the same work. A meaning hit requires the original and the exact later interpretation. When a previous interpretation is returned it is checked too. The old reader had no meaning API. A missing first trial denotes the final holdout. The diagnostic separates a missing original classification (`no_creation`), no correctly typed link (`unlinked`) and a correct general link that did not yield a usable answer (`linked_but_missed`). A general link alone does not establish personal authorship. Negative controls and unrelated questions have their own categories.

Keep the reader opt-in. The next experiment should distinguish a remembered third-party statement from an explicit contrast between the writer's earlier and current views, then test recognition of the original and retrieval separately on new stories.
