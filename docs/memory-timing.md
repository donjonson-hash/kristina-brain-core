> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# When is there enough evidence to choose?

Enable `memory_timing=True` on top of [pause observation](memory-pause.md). All earlier settings are required. The default is off. This experiment changes one private comparison between exactly two accepted intentions. It leaves the individual appraisals, outreach rules, reservations, cooldowns and tick frequency unchanged.

## Eligibility

Stage 10 retains up to eight supported outcomes per relationship. A completed wait that clarified two alternatives can raise the lead required next time. A wait that left exactly one eligible alternative can lower it. Neither direction is a judgment that waiting caused the outcome. A tie that stayed open, incomplete feedback, losing both alternatives and a declined message supply no directional evidence.

The two current intentions and both observations of a past wait must belong to the same author in the same relationship. The adjustment is recomputed from the retained sources. It requires a new supported observation about a current candidate that occurred after the previous wait was reviewed, with a later source revision than both observations. The episode cannot explain its own result. Withdrawal of a supporting observation removes its contribution on revalidation. A reset clears the history. There is no separate accumulating timer.

## Timing

Elapsed time runs from recording the open choice to registration of the second of the two original emotional observations. It uses the later of the two registration timestamps, regardless of order. A delayed registration counts as late availability. A late background check alone does not lengthen this measure. Idle ticks cannot increase the weight or force selection.

For each eligible wait of duration h hours the weight is 6 / (6 + h). C is the total weight of clarifying waits and N is the total weight of narrowing waits. Starting from the stage 09 margin, the required lead is

```text
clamp(base + 0.024 × (C − N) / (1 + C + N), 0.01, 0.09)
```

The decision still requires a strict lead above the margin. The six-hour scale, direction, amplitude and bounds are design choices. The report at `memory.priority.timing` contains the individual durations and weights, base and adjusted margins, and `without_timing`. This last field reranks identical current scores with the stage 09 margin. Once the two paths diverge, a local reranking does not remove indirect effects on later comparisons.

## Reproduction

Run `python examples/memory_timing.py`. Fourteen scripted histories use fixed UTC clocks and temporary SQLite stores. Both main comparisons have disabled controls. Two further controls keep statement times, review times and scores identical while changing registration time. Additional cases cover later arrival, repeated waits, incomplete feedback, continued uncertainty and an advantage too small to choose. The design tests the rule near its decision boundary. The examples are not a sample of real conversations.

The nine tests in `tests/test_memory_timing.py` include restart, simultaneous calls, delayed input, mixed authors, withdrawal, a concurrent reset and long idle time. The private report stays out of the language model and has no delivery authority.

[Revising a habit of waiting](memory-habit.md) describes the optional next comparison.
