> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# Preserving a priority in the face of contrary feedback

Set `memory_preference=True` with [habit revision](memory-habit.md) and its dependencies enabled.
The default is off. The preference concerns which discrepancy to examine next. It gives no
permission to contact someone, make a commitment or disclose the comparison.

## Evidence of preference

We use repeated revealed choices as an observable proxy for value. We cannot infer subjective
attachment from them. While exactly two accepted intentions compete, the core records whether
the same selection would have occurred at the threshold from stage 12. This marker precedes
feedback. Trials from older versions without a marker do not count retroactively.

An opportunity completes only when a later comparison receives one independent observation
per side under the [paired outcome rule](memory-criteria.md). Keep the last eight completed,
supported opportunities in this relationship, including those with neutral feedback.
A missing or split pair creates no opportunity. Reset, eviction and withdrawal can remove
support. Private history uses the same atomic update as the underlying comparison.

Use the trailing run for the same ordered pair of source IDs, checked for a common observer
and author across both topics and their feedback. Count distinct dialogue revisions of
choices that did not need this adjustment. Feedback from assisted choices still counts
toward cost. Unresolved or unobserved decisions are not votes. The term "run" refers only
to completed opportunities. It is not a count of ticks or every intervening thought.

## Boundaries

Let n be the number of unassisted choices in that run. Let c sum the magnitudes of negative
differences below −0.05 between subsequent appraisals of the chosen topic and its rival.
The correction requires n ≥ 2, c > 0, the preferred topic still ahead, the same two intentions
still eligible, and both evidence lists unchanged since the latest completed pair.

For stage 12 threshold t above 0.05 the new threshold is

```text
max(0.05, t − 0.015 × n / ((1 + n) × (1 + c)))
```

Otherwise t stands. Selection still requires a strict lead. The adjustment cannot promote
a runner-up, break a tie or turn a wish into an intention. This experimental floor, scale
and minimum count were set by the developers. The private report at
`memory.priority.preference.without_preference` compares the same scores at t. It does not
undo indirect effects of earlier decisions on the history. Separate disabled runs cover that.

## Replay

Run `python examples/memory_preference.py` with the project installed. Fourteen scripted SQLite
histories contain 119 ticks at fixed UTC times with explicit appraisals. No language model
or real conversation is involved. The scenarios were chosen near the decision boundary.

The repeated and interrupted histories reorder the same events. At 18:14 the evening and
morning scores are 0.30614167 and 0.24799167 in both, with the same comparison feedback
of −0.08, three unfavorable outcomes and one favorable outcome. Only the repeated history
has two qualifying evening priorities in its final run. Its threshold falls from 0.062 to
0.05274074, admitting a lead of 0.05815. The other history remains open. Both disabled runs
remain open. Reversing the topic names reverses the selected topic.

In a separate pair, two adverse differences of −0.10 and −0.09 leave a lead of 0.06440
above 0.06159664. Making the second difference −0.12 both changes the current scores and
reduces the correction. The lead of 0.06065 then falls below 0.06180328. A subsequent
observation can also make the rival win. This is relative appraisal, not evidence that
the choice caused harm or that retaining it was beneficial.

[Returning to a topic and coexistence](memory-values.md) describes the optional private observations.
