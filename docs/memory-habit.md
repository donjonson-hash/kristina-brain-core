> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# Revising a habit of waiting

Set `memory_habit=True` with [timing](memory-timing.md) and its dependencies enabled.
The default is off. Only the lead needed to prioritize one of two accepted intentions changes.
This comparison has no authority to send, schedule, reserve, or reveal a message.

## Observable rule

Use the directional samples admitted by timing in review order. These come from at most eight
retained waits in this relationship. Timing checks the authors of both past and current
candidates, the paired outcomes and the independent observation that enables a later comparison.
An outcome never decides its own admission. Incomplete feedback, unresolved comparisons and
loss of both options do not count in either direction. Consecutive means adjacent in this
filtered sequence, not consecutive ticks or messages.

Two successive clarifications or two successive narrowings establish a direction. A single
contrary outcome still contributes to the ordinary weighted margin but does not replace the
direction. Two successive contrary observations revise it. Recompute the stage 11 margin
using the first of those two observations and all later eligible observations. Further
confirmation keeps that start point. A later reversal can move it again. Earlier samples
remain visible in the private report until they lose support or leave the window.

No additional state is stored. On each comparison, replay the supported window. A withdrawal,
a reset or expiry of older support can remove the evidence for a reversal. The report only
describes the currently reconstructable history, not a lifetime count.

## Private controls

`memory.priority.timing.habit` reports the established direction, a pending contrary sample,
the number of changes and the number of leading samples excluded from the current adjustment.
`without_habit` reranks the same scores with the full timing history. The separate
`timing.without_timing` uses the stage 09 baseline. Neither local control simulates subsequent
changes in exposure. The example also runs separate histories with revision disabled.

## Reproduction

Run `python examples/memory_habit.py`. Ten scripted histories use fixed UTC clocks, temporary
SQLite databases, bilingual statements with fixed programme names, and explicit appraisals.
The exact-claim parser distinguishes statement forms across languages. The experiment does
not test semantic equivalence or interpret natural dialogue.

| History | Lead | Full threshold | Revised threshold | Full choice → revised choice |
| --- | ---: | ---: | ---: | --- |
| earlier | 0.06465 | 0.06930673 | 0.05408840 | open → evening |
| later | 0.07165 | 0.06569327 | 0.08091160 | evening → open |
| weak | 0.05865 | 0.06569327 | 0.08091160 | open → open |
| strong | 0.08215 | 0.06930673 | 0.05408840 | evening → evening |

The two main histories also have mirrored topic order and single-exception controls.
The two-confirmation rule is a design choice. These deliberately near-boundary cases
demonstrate a mechanism, not independent discovery of a rule, better outcomes or causation
of a lost option by waiting. An open choice at the final tick has no guaranteed resolution.

[Preserving a priority](memory-preference.md) describes the optional next comparison.
