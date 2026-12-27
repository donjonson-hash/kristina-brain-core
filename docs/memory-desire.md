> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# When a memory gives rise to a private wish

Enable `memory_desire=True` on top of the [quiet revisit profile](memory-revisit.md). The default is off. The experiment models one specific wish, to understand a discrepancy between two remembered accounts. The kind of wish and the coefficients are design choices. Its existence, subject, timing and subsequent decisions are determined by the core. The host never submits a wish, target rating or choice.

## Two moments

1. An eligible cue-free, non-reserving heartbeat after a period of rest can revise an appraisal. Only this private revision can form a wish. Its strength is the absolute change of rating times (0.5 + current curiosity), capped at 1. Values below 0.12 do not form a wish. The record and its grounds commit in the same transaction. There is no intention yet.
2. A later eligible heartbeat can weigh a wish. Thereafter reconsideration requires a change in eligible experience. Time, a mood change or repeated reads alone cannot promote a wish. A new review may take priority over deliberation on an older one.

## Personal evidence

The optional subject index is built on registration using the exact normalized object from the limited claim grammar, scoped to one relationship and author. Other verbs about that object may supply experience. The source and its contrary statement cannot vote. A different object, report, dream, other speaker, withdrawn assessment or disputed proposition cannot supply a rating. The earliest eligible occurrence of another proposition is used once, with its original automatic emotional assessment. A later correction can invalidate that evidence. Hearing a statement is distinct from establishing an external fact. Matching words do not prove that two events refer to the same real-world object.

In a quiet pass the engine retains up to eight recent wishes, each with up to eight decisions. A subject with more than 16 indexed records defers deliberation. It does not silently use a partial sample. Records lacking the new subject index are not backfilled. A withdrawal of the original reading or loss of its supporting link retires the derived wish on revalidation. Clearing the relationship removes the private history.

## An explicit experimental choice rule

The score adds three terms.

- Readiness equals the stored strength plus 0.25 times (energy − anxiety), minus 0.35.
- Experience equals half the sum of independent signed ratings divided by one plus their count. No applicable experience contributes zero.
- A previous intention contributes +0.06 and a previous release contributes −0.06. An open wish contributes zero. When previous evidence is invalidated the continuity term is removed. This is a bounded preference for the previous choice, not a learned trait.

Above 0.05 the core accepts a private intention to compare the next relevant account. Below −0.05 it releases the wish while retaining the decision. In between it keeps the wish open. The intention records the original pair and each subsequent comparison can name newly consulted sources. A release can be reconsidered. There is no timer that converts an unresolved wish to a commitment.

## Inspect the decision

The authenticated quiet heartbeat includes `memory.desire`. The summary identifies a new or changed record or one retained record. It is not a complete list. The states are `none`, `wish`, `intend`, `release` and a diagnostic `defer` when evaluation is unavailable. The decision records the evidence, score and two counterfactual choices. Each removes one term with the other inputs held fixed. Removing the generating memory structurally precludes the wish. These interventions cannot erase effects already present in the emotional state.

No public action, obligation, prompt hint, reservation, goal, learning update or executable DurableIntention is created by the wish. Ordinary policy can independently propose contact. A read-only outreach preview does not advance or simulate a private decision.

## Replay

Run `python examples/memory_desire.py` with the package installed. Nine invented histories produce 31 quiet ticks with fixed clocks, a temporary SQLite database per history and explicit input appraisals. The example verifies both directions of reconsideration, compares identical initial warmth on related and unrelated subjects, and checks that all nine histories stay silent. The outcomes show what the rule does under these conditions. They are not measurements of subjective human experience.

See [competing wishes](memory-priority.md) for the optional limit on simultaneous private comparisons.
