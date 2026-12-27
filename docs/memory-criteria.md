> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# A personal margin for choosing a priority

Enable `memory_criteria=True` on top of [priority](memory-priority.md). This opt-in experiment learns one number per relationship. It changes how much separation two accepted intentions need before one gets the next comparison. It leaves the individual appraisals, eligibility, consent and external action rules alone.

## What can update the margin?

A selected intention and its unique closest rival open a comparison with a timestamp and dialogue revision. No selection, a single candidate or tied runners-up provide no basis for training. Idle reads leave the comparison alone. A new review or incomplete ranking suspends it.

At the next changed evaluation, require exactly one new independent signed observation for each side, both recorded in later dialogue revisions and occurring strictly after the choice. The selected intention must have actually compared its new evidence. Previous evidence must still be intact. If the two observations are split across evaluations, if one is missing or if multiple observations compete on either side, the pair contributes nothing. A later decision may open a fresh comparison. No retroactive pairing takes place.

Subtract the rival's new appraisal from the selected intention's new appraisal. A difference above 0.05 is counted as favorable, below −0.05 as unfavorable, and the closed interval between them is ignored. This measures agreement with later relative appraisals. A priority does not cause the external observations. Unobserved alternatives, including the possible value of waiting, are not assigned invented rewards.

## How history changes the next choice

Keep up to eight recent qualifying pairs in the same relationship. With F favorable and U unfavorable pairs, the required lead is

```text
0.05 + 0.03 × (U − F) / (1 + U + F)
```

The difference between the top two scores must strictly exceed this margin. A single candidate can still be selected. Equal scores cannot be resolved by this rule. Repeated observations cannot accumulate credit just by waiting. The window, noise tolerance, direction and magnitude of adjustment were specified by the developers. The rule does not discover what counts as a desirable consequence.

The private report `memory.priority.criteria` includes the margin, counts, latest retained outcome and `fixed_rule`, a local comparison on identical scores with the original 0.05 margin. The latest outcome can appear on multiple ticks without being counted again. Removing support at revalidation removes that pair's direct contribution, including when learning is disabled but the supporting wishes are re-evaluated. A full reset drops the history. Changes use the same atomic state transition as the underlying private decisions.

## Reproduce

Run `python examples/memory_criteria.py`. Thirteen synthetic histories cover 79 quiet ticks. The matched pair uses calibrated inputs to obtain identical final scores. Separate runs hold the later observations fixed while reversing the initial choice. Three control runs use stage 08 with no adaptation. All histories use fresh SQLite files, scripted appraisals, a fixed clock and no language model. Tests in `tests/test_memory_priority.py` also cover concurrent decisions, withdrawal, split observations, a reset during commit, restart and separation by relationship.

See [what followed a pause](memory-pause.md) for the optional records of declines and unresolved choices.
