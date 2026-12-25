> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# Stage 14. What does a return to a topic tell us?

Enable `memory_values=True` on top of [preference](memory-preference.md) and its prerequisites.
The flag is off by default. The private report `memory.priority.values` is observational.
It leaves scores, eligibility, priorities, outreach and prompts alone. The tracked unit is
one source-anchored discrepancy within a relationship. Nothing declares a subject valuable
ahead of time. No evidence is not a negative judgment.

## From choices to evidence

Use the last eight completed opportunities that stage 13 still supports. A comparison stores
both scores, the two experience terms and the threshold before preference when exactly two
intentions were eligible and the same topic won without the stage 13 adjustment. A later
paired observation must confirm completion. Neutral and adverse feedback can both complete
a choice. The most recent unconfirmed choice cannot serve as evidence for itself.

A return requires an earlier selection, a selection of the alternative, and a switch back.
A long uninterrupted run is not a return. The chain requires the same pair, the same
observer and author across the anchors and outcomes, increasing dialogue revisions and
contiguous reviews. Missing comparisons, a legacy record lacking a snapshot, and decisions
needing the preference adjustment break the chain. Previously supported returns can remain
visible when the topic is temporarily unavailable. Withdrawing a source removes dependent
evidence. Window expiry or a reset can remove it too. There is no separate accumulating grade.

## Two controls at the point of return

Freeze current eligibility, readiness, continuity and the pre-preference margin. Replace
one topic's current experience term with its previous one and rerank the same candidates.

- **Needed.** Restoring the returning topic's previous experience removes its win.
- **Sufficient.** Restoring the alternative's previous experience leaves the returning topic ahead by enough to win.

A return can need both updates. Neither control reruns the entire history or establishes
causality outside this comparison. A preliminary check using the entire previous score of
the rival gave a different answer after eight unrelated messages raised both scores equally.
The `plain` and `background` cases guard against this error.

A topic has inconclusive evidence after zero necessary contributions, provisional evidence
after one, and recurring evidence after two or more. Without a confirmed return the report
is undetermined. This is a developer-defined proxy, not a measure of subjective attachment,
a permanent identity or a value ranking. In particular, recurring does not mean sufficient.

Run `python examples/memory_values.py` for 14 scripted histories, 141 quiet ticks. Cases
include loss and restoration of eligibility, an unchanged preference, a one-sided update,
a switch driven by the rival, and three matched runs with tracking off.

## Stage 15. Coexistence and the next priority

Run `python examples/memory_coexistence.py` for a separate six-run experiment (72 ticks).
The same six earlier choices yield two confirmed returns per topic. All four need both
experience updates. At 20:36 UTC both topics score 0.25695. Branch by changing only the
next paired appraisals. At 21:47 the threshold is 0.07571429 in all branches.

| New appraisals (evening, morning) | Evening score | Morning score | Priority |
| --- | ---: | ---: | --- |
| 0.96, −0.72 | 0.28451111 | 0.19138333 | evening |
| −0.72, 0.96 | 0.19152778 | 0.28506667 | morning |
| 0.5037, 0.50 | 0.28036111 | 0.28036111 | open |

Both return histories are unchanged at this comparison. The choice is still open at the
branch point, so there is no prior winner to credit for the new pair. Every branch has a
control with tracking off. All exposed replay fields except the values report agree.
This protocol introduces no additional production flag or steering rule.

Both examples use temporary SQLite databases, fixed UTC clocks and scripted appraisals,
including boundary cases. No language model or real dialogue is involved. Repeated prefixes
and paired controls are not independent statistical observations.
