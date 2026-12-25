> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# What followed a pause?

Enable `memory_pause=True` after [personal criteria](memory-criteria.md). The default is off. The private report is `memory.priority.pause`. It separates a declined proposal to contact someone from a tie between two internal intentions. Neither creates a job, modifies the sending policy or assigns a reward to silence. These records are excluded from the model-facing MCP decision tool.

## A decision not to initiate contact

On a reservation-enabled heartbeat, the original proposal must pass the policy gates. Memory must then change it from `message` to `memory_decline`. The first experiment requires one confirmed or observed, subject-indexed source with its original automatic appraisal. Removing it in a fixed-input calculation must restore `proceed`. This is evidence about the proposal, not about delivery or the person's hypothetical reply.

Before recording a decline the core checks both revisions, the dialogue, budget and opportunity time under the ingestion lock. It neither reserves a slot nor touches the cooldown. A preview, a non-reserving tick, an insufficient impulse, a request for space, an ambiguous reconsideration, a scheduling block and a failed delivery cannot establish a deliberate decline. A repeated call on the same dialogue revision cannot create a second record. Only one interval may be pending.

A later quiet pass checks the next registered turn within 24 hours of simulated time. The same speaker must offer a different supported statement on the same subject in the very next dialogue revision. The source must still be the latest observation when checked. A later confirmed delivery before that check makes attribution ambiguous. A return can have a positive, negative or absent appraisal. A timeout, ambiguous source or unrelated topic yields `unknown`, never an inferred loss or benefit. The unobserved alternative always remains unknown. A new review may delay this check. The core keeps up to eight episodes per relationship. Revalidation drops withdrawn support. A quiet revisit with pause tracking off clears the silence journal.

## An open internal choice

When exactly two eligible intentions are too close to rank, the core records their lead and the required margin. On the next changed evaluation it requires one new observation per side, as in stage 09. With complete evidence, it checks the original margin and counts one of three outcomes.

- `clarified` means both intentions remain eligible and one now exceeds the original margin.
- `still_open` means both remain eligible and neither clears that margin.
- `narrowed` means fewer than two remain eligible. An intention becoming an open wish is sufficient. This says nothing about whether an external opportunity was lost.

The report includes counts and the observed fraction of clarified cases among up to eight retained pairs in this relationship. An empty denominator yields null. This descriptive measure is separate from the previous choice rule. A missing observation may still change the current priority but cannot train the history of pauses. Earlier decisions are never invented. Withdrawal of an input removes its contribution when the supporting wishes are revalidated.

## Reproduce

Run `python examples/memory_pause.py`. Fourteen synthetic scenarios run in separate temporary SQLite stores. The contact examples lower the proactive threshold to 0.34 to make the decision boundary observable. The internal-choice examples retain the stage 08 profile. The clocks, observations and reactions are explicit. No language model or transport is used. Some non-reserving ticks propose messages, and the example checks that no slot is claimed and no executable intention created. See `tests/test_memory_pause.py` for concurrency, restart, case isolation, retraction and schedule controls.

See [timing a later choice](memory-timing.md) for the optional influence of supported waits on a subsequent priority decision.
