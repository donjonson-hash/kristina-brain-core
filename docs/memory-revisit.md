> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# Quiet review and its effect on the next decision

Enable `memory_revisit=True` on a profile with `memory_reflection`, `memory_reappraisal`, `memory_routing` and `memory_coordinator`. The new flag is off by default. No database migration or background service is required. The host supplies actual heartbeats. Passing time by itself does not run code.

## The quiet pass

Two statements such as “Мы отменили вечернее чтение.” and “Мы не отменили вечернее чтение.” share a proposition and disagree in polarity. Neither has an explicit correction marker. At registration the journal remembers up to eight recently encountered distinct equality keys. The host supplies neither a target for revision nor a replacement value. The [explicit correction and prediction routes](memory-reflection.md) retain their previous behavior.

At least one hour after the latest activity or eligible registration, a regular `heartbeat_tick` without cues, a memory tick index or a reservation request can review these keys. Each indexed search takes up to three rows. Exactly two active, verified incoming sources from the same author and observer must match. Three matches are ambiguous. Their order and times, original rating and basis must satisfy the ordinary review rules. The judgment concerns the response to hearing contradictory statements. It does not establish which assertion describes the outside world. The limited grammar does not establish the identity of two real-world events with the same name.

The pass selects at most one eligible episode, preferring the strongest original response and then the latest supporting revision. It drains the pending keys together. Another pass needs new input. The comparison, revision, basis watermark and private reference commit under both dialogue and memory revision checks. No raw text or rating is saved in the pending list. Two workers cannot append the same revision. Reset clears pending keys, the reference and journal. A live diagnostic heartbeat can also trigger the pass. Use `preview_proactive` for read-only projections.

## Comparing choices

The reviewing tick cannot reserve a send. On a later tick the private reference is usable for up to 24 hours in an unchanged dialogue. The original source and its basis are checked again. The reference is never inserted into the list of items for prompt generation. A cue-free decision may use the revised appraisal privately. For an explicit query the normal selection must already contain the revised source. A new conversation turn ends the private effect. After expiry the version remains in the journal for ordinary cue-based recall.

The private fields under `memory.reappraisal` answer distinct questions.

- `control` records the proposal after ordinary policy checks, before reappraisal.
- `without` removes one contributing event while holding all other decision inputs fixed.
- `prior_version` changes only the revised rating back to its prior value. `choice_changed_by_revision` compares these two choices. Earlier emotional effects remain present in both arms.
- A prior policy hold always wins. Only a final message decision and a successful separate reservation can permit delivery.

Run `python examples/memory_revisit.py` with the package installed. Four synthetic histories yield 32 projections. At 14:10 UTC the cue-free control proposes a question while the remembered episode leads to a pause with either rating. At 17:10 the initial rating would still lead to a pause and the revised one permits the existing question. With the feature disabled and no cue there is no recall at all, so the proposal also survives at 17:10. The difference at that hour is between two versions of the same recalled memory. The 0.35 threshold is a deliberate boundary test. With the default 0.62 threshold the impulse is too weak for contact. These projections never send messages.

For a separate, optional private wish after a revision, see [Memory and desire](memory-desire.md).
