# Which words came before the edit?

[Autonomous memory, stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · Offline experiment, 18 December 2026

A writer mentioned two cups, rewrote the scene with twelve, dreamed of twelve and later claimed the first draft had twenty-three. The conversation can establish what she **said** before the edit. Only the manuscript can establish what it contained. The writer can still revise the story.

## Contract

The application authenticates both the relationship and the observer. It registers sources with [routing](autonomous-memory.md) enabled and retains its own immutable journal. The Python helper is an explicit read. No existing reply, heartbeat, HTTP endpoint, profile, storage schema or delivery path calls it.

```python
from kristina_brain.source_monitor import monitor_sources

async def find_earlier(brain, scope, observer, cues, classify):
    view = await monitor_sources(brain, scope, observer_id=observer, cues=cues)
    if view.status != "ok":
        return view.status, None
    # A host callback resolves and verifies every row and marks all candidates.
    statements, edits = classify(view.sources)
    choice = view.before_edit(statements=statements, edits=edits)
    if not await view.is_current(brain, scope):
        return "stale", None
    return choice.status, choice.source_id
```

- The monitor reads up to seven working items, keeps direct associations and rejoins their IDs to scoped journal entries in one batch. It checks the active interpretation, cues, observer, event, kind, author, time and dialogue revision. Missing rows and inconsistent traces invalidate the read.
- The host must verify ownership, delivery, role, content, topic, visibility and the current input against its own journal. Pass all relevant IDs, including later claims. Discard the result on a failed check. Use the same engine and relationship throughout. The final revision check cannot lock a future delivery.
- A quote requires one delivered statement by the observer before one identified edit. Dialogue revisions order equal timestamps. Opposing clocks or competing earlier sources give no winner. A dream, a guess or a reader's words cannot be a statement or edit. An unmarked retelling can still fool a host classifier.
- The search is bounded. The returned ID identifies the only matching earlier statement in the selected set. Earlier records can lie outside that set. A missing source does not establish that the conversation never happened.

[The Russian example](../examples/draft_recall.py) demonstrates topic and edit cues on the host. It keeps exact text outside the core. It handles a narrow family of questions and uses no list of expected quantities. Word prefixes can match unrelated subjects and paraphrases can escape its rules. Prefer stable work and revision IDs when the host has them.

## Offline experiment

The replay uses synthetic conversations, a temporary SQLite journal, sleep consolidation and a restart. The early statement precedes at least 32 intervening messages. The host encoder limits the query to 16 cues. Each arm retains the same system message, 20 recent messages and final question. One extra user data block may contain at most 240 characters of evidence. Only the unmodified control is returned by the local shadow switch. Database dumps and the input are compared before and after the alternative reads.

**C** is the previous stage 5 selector. It considers an older statement and a visible edit. **D** adds the source monitor and the host example. It uses C outside the route, leaves visible quotes in place and drops stale results in favor of the stock prompt. For an unresolved early query it can add a bounded uncertainty note. That note does not remove a conflicting retelling from recent history.

The metric below counts exact earlier statements present in the constructed input. The denominators include only questions with a known original. No response quality is inferred from these counts.

| Histories | Version tested | C | D |
| --- | --- | ---: | ---: |
| N, first look | D1 | 2/6 | 0/6 |
| R, first look | D2 | 8/8 | 7/8 |
| T, first look | D3 | 5/6 | 4/6 |
| All 72 previously inspected histories, replay | D4 | 25/34 | 34/34 |
| U, separate 20-history check with D4 frozen | D4 | 8/10 | 7/10 |

[Case-level results](experiments/2026-12-18-source-monitor.csv) include the initial results for each fresh panel. A blank availability field means there was no original to retrieve. C, H and V came from the earlier experiment and had already been inspected. This table measures retrieval, unlike the answer scores in [PR #72](https://github.com/donjonson-hash/kristina-brain-core/pull/72).

## Findings and decision

- On the 72 development histories, D4 recovered V03 (13 envelopes), V06 (16 chairs) and V12 (10 pears). C01 supplied the earlier statement about two cups. In all 20 missing-source histories, including C03, C04 and V11, D4 added an uncertainty note. On 18 other questions it left C unchanged. All A, B and C prompts from the original 32 histories matched the previous capture.
- The early panels exposed fragile vocabulary and inflection handling. D2 confused the writer's own possessive with a reader's question. D3 missed a visual edit and rejected a statement following a rhetorical question. We used these panels to revise the example. They cannot estimate generalization of D4.
- D4 was frozen before the U panel. An early read during panel preparation was discarded. Only the finalized, checksum-verified 20 histories count. Six early statements were found by both selectors. D4 alone found the ballad in U01. C alone found the atlas and the poetry collection in U05 and U13. The host missed the corresponding edit verbs. Both missed U10, whose query described a revision indirectly. **The original was already among the stock candidates in all three D4 misses.** Both arms signaled uncertainty in the six missing-source cases. The four questions about a dream or later revision passed through unchanged.
- There is no demonstrated advantage on unseen language. Keep the experiment offline. A useful next comparison is to attach an explicit work ID and revision link at capture time, then evaluate on fresh language. Preserve the separate evidence for a statement, a dream, a retelling and an actual manuscript.
- The separate-role Gemini request returned HTTP 401 before generation. No new model answers were scored. Before a pilot, check answer attribution and fabricated details with native message roles, especially when no original exists.

Frozen D4 example SHA-256 `752ef6336ad872ac3b696e5f4013cb753b43a5ca737ec9d5477f6c8368ec968c`. Final U panel SHA-256 `3b7d3f32a469168cbabf3b970999ecd004ef7ad877ebc2a9297155dd266f1820`.

## Local checks

From a checkout with development dependencies installed, run

```sh
python -m pytest -q tests/test_source_monitor.py tests/test_draft_recall.py
```

The tests use local SQLite. They cover a restart, conflicting sources, author and role boundaries, withdrawal, concurrent reset, competing edits, missing host text and changed quantities. Reproducing the full panel also requires the separately maintained host adapter and synthetic replay fixtures.
