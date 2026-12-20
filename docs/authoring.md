# Possible creative events in ordinary replies

[Autonomous memory, stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · Offline Russian-language experiment · 18 December 2026

A writer can remember the first draft incorrectly, picture a different ending, or change her mind about a story without changing its text. This experiment infers one tentative reading of a delivered reply at a time. It keeps these readings separate from [witnessed revisions](work-revisions.md), scene facts and delivery decisions.

For event roles and questions about how the writer interprets her work, see [Story events and personal interpretations](meaning.md).

## Local Python use

Enable memory routing on a test profile. Set `infer_authorship=True` on each reply you want to analyze. The default is off. Supply the usual authenticated scope, immutable source and delivery receipt. There is no new HTTP surface.

```python
from kristina_brain.authoring import recall_opening

turn = await brain.record_assistant_reply(
    scope_id=scope, reply_id=source.event_id, reply_text=text, infer_authorship=True,
)
if turn["accepted"]:
    await brain.record_memory_source(scope, source=source)

# On a later reader question, after checking the relationship and current input
view = await recall_opening(brain, scope, observer_id=writer, question=question)
if view.status == "candidate" and view.first and view.edit:
    first, change = resolve_exact(view.first), resolve_exact(view.edit)
    rename_valid = view.via is None or bool(resolve_exact(view.via))
    if first and change and rename_valid and await view.is_current(brain, scope):
        inspect_locally(first, change)
```

Here `resolve_exact` and `inspect_locally` stand for application callbacks. Validate ownership, exact text, role, receipt, time, current input and visibility against the host journal. A reference only attests to a delivered statement. Independent evidence is required for the actual contents of a manuscript. See [the runnable example](../examples/authoring.py) for an isolated local journal.

## What persists

- The language rules operate when the turn is staged, before any future question. Only flags and scope-specific fingerprints of titles and word stems enter the new hints. Fingerprints permit matching within a relationship. They are not a confidentiality boundary.
- During source registration, the existing transaction appends a versioned creative interpretation and its private index cues. Only the exact routed reply can consume its hints. Explicit work links and typed dreams, fiction and observations keep their existing route. A retry cannot add an interpretation to an old source.
- The five readings are `create`, `edit`, `recall`, `rethink` and `imagine`. The replay calls the absence of an inferred reading `other`. The host can inspect `meaning_id` in the creative zone, prefixed by `authorship.v1.`. Only an inferred edit with a single valid earlier basis can supply the second endpoint. An interpretation never advances the authoritative work chain.
- Exact normalized titles take precedence. A fallback compares an ordered whole-title fingerprint after removing common Russian case endings. It must be unique. Without a title, shared subject cues may connect remarks. When these cues are ambiguous or an edit leaves out the original theme, the [association experiment](associations.md) can compare several details of the original drafts. An elliptical editing remark can use the only project within four dialogue revisions when there is no competing project, title or stated subject. A reader's question cannot use this shortcut. An ambiguous title, a missing link, withdrawal or reset may prevent retrieval.
- The reader returns `pass`, `unavailable`, `ambiguous`, `stale` or `candidate`. It checks the active interpretations, including any intermediate rename in `via`, the source relationship, author, delivery, dialogue order, time and the shared memory revision. Withdraw a reading through the existing creative-zone interpretation API. A reset removes its index. The host remains responsible for retention of its own originals.

## Limits

The rules target short Russian prose by this narrator. They can miss inflected titles, implicit references and unusual wording. Shared stems can connect unrelated topics. The recognizer takes one reading per turn and abstains on multiple distinct quoted titles except for a supported directional rename. It does not resolve arbitrary dialogue, train a model or guarantee factual accuracy. No bot, heartbeat, provider or delivery integration is enabled.

## Replay protocol

The runner supplies a sequence of plain strings, followed by a question. All author lines use the same ordinary statement type, including descriptions of dreams. The recognizer receives no editor operations, work IDs, target indices, expected classes or expected answers. The host appends 32 neutral turns, consolidates memory, restarts SQLite and then asks the question. The saved results include the predicted roles, relationships to earlier entries and any exact quote.

A hit requires the requested original, the unchanged words of that source and a later edit of the same work. An answer for an absent or ambiguous original is a wrong attribution. A withheld candidate for an available original is a miss. Role accuracy, edit linkage and retrieval are separate outcomes. The questions assess retrieval only, with no generated answers.

### Results on new material

Each row represents the first evaluation on a separate synthetic set of 24 stories, 144 replies and 24 questions. Two exploratory runs informed later rule changes. The final control set was scored after freezing the rules. Sets differ in wording and difficulty, so the rows do not measure a change on the same material.

| First evaluation | Correct roles | Correctly linked edits | Exact pairs retrieved | Withheld when required | Incorrect pairs returned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Y and Z, exploratory | 125/144 | 23/33 | 10/17 | 7/7 | 0 |
| W and P, exploratory | 129/144 | 16/33 | 6/17 | 7/7 | 0 |
| F, final control | 118/144 | 28/33 | 14/17 | 7/7 | 0 |

The control returned 8 of 9 requested pairs for the first group, and 6 of 8 for two similar works. Three missing originals returned `unavailable` and four ambiguous questions returned `ambiguous`. Of 36 edits, 33 had an earlier creation in the transcript. Of 30 inferred edit links, 28 were correct. Across all 60 linked readings, one referred to another work.

- **F04** linked a lighthouse edit to a story about a weather station. The missing lighthouse original caused the question to yield no quote. The wrong association remains a risk for a question about the weather station.
- **F19** interpreted rereading and a change of mind as a textual edit. The question concerned the other work, which was retrieved correctly.
- **F07, F20 and F22** missed an available pair. They expose gaps in untitled narration, distinguishing quoted dialogue from a title and distinguishing a character's dream from the author's dream.

Reinterpretation was the weakest class at 8/18. The other correct counts were 31/36 creations, 31/36 edits, 21/24 recollections, 15/18 imaginings and 12/12 unrelated replies. A correct quote on one question cannot certify every underlying connection. Keep the experiment offline.

At commit `7a84cb7`, the [per-case CSV](experiments/2026-12-18-authoring.csv) is a replay of the **frozen control** rules across 188 histories. Only the 24 rows marked `control` are new for these rules. The other rows cover the two development sets and 116 adapted earlier cases. Their inputs omit the former editor metadata. The CSV uses zero-based line indices. A dash in `bases` indicates no link. The `basis_check` field tests work identity only. Compare the predicted and expected roles separately to detect errors such as F19. The earlier first evaluations are preserved separately in the experiment archive.

### Follow-up on the two bad links

After examining F, we asked about the weather station in F04, then asked about the window seat after just two lines of F19. Neither question should have yielded a pair. Both returned an actual first line accompanied by an invalid edit. The first evaluation above remains unchanged.

The follow-up requires a topic match for an untitled edit when the original has an explicit topic. It also distinguishes rereading from rewriting. Both diagnostic questions now return `unavailable`. These are targeted regressions. Existing private readings are not retroactively rewritten. Replay into a clean test scope to evaluate changed rules.

| Evaluation | Correct pairs | Correct abstentions | Wrong pairs |
| --- | ---: | ---: | ---: |
| F, replay after seeing the errors | 13/17 | 7/7 | 0 |
| Q, 12 new focused questions | 3/4 | 8/8 | 0 |

The [stricter replay](experiments/2026-12-18-authoring-guarded.csv) on the same 188 histories dropped from 75 to 62 hits across 107 available pairs. The other 81 histories consist of 53 negative controls and 28 unrelated questions. In F, 120/144 roles were correct and 27/33 available edits were correctly linked. The new abstention in F02 illustrates the cost. The writer replaced a bottle with a box but did not repeat the declared topic of the fairy tale. Q10, a counting rhyme, was missed on the fresh set. Q deliberately tests cross-work attribution and rereading. It is too small to estimate general accuracy. These results justify more work on identifying the same work across changes of wording before a pilot.
