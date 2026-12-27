> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# Which wish gets the next comparison?

Enable `memory_priority=True` on top of [private wishes](memory-desire.md). The default is off. This experiment limits one specific resource in one relationship. Only one accepted intention can compare its next relevant evidence against the previous set on a quiet pass. No intention authorizes outreach. There is no shared ranking across people.

## The trade-off

Each wish about conflicting accounts still has its own history, evidence and acceptance decision. Even an intention without priority can be reconsidered on independent evidence. Losing priority never withdraws an intention. A wish does not become an intention by waiting.

1. A new emotional review takes the whole quiet pass and suspends priority. A second call at the same instant cannot bypass this pause.
2. On a later eligible pass, the **previously selected** intention alone records newly compared sources. With an intact baseline, it computes the signed change in the experience term. Other intentions can use the observations for ordinary appraisal but do not perform this comparison. No retroactive comparison is credited to the next winner.
3. Rank the accepted intentions by their last decision scores. Those scores already include the local history and previous choice from stage 07. They may have been recorded at different times. No recency or incumbency bonus is added here.
4. A single eligible intention gets priority. With several, the top score must exceed the runner-up by more than 0.05. Equality or a smaller lead leaves the choice unresolved. This margin, the one-slot limit, the wish type and the appraisal rule are experimental design choices.

The selected source ID is committed alongside the wishes under the existing revision checks. On a stable pass the result can be derived without another write. A withdrawal removes the affected wish when revalidated. With incomplete evidence (more than 16 indexed observations on a subject) the overall ranking is deferred while other subjects can still be revalidated. A reset removes the selection. The existing bounds of eight wishes and eight decisions per wish apply.

## Inspection

The private, authenticated quiet heartbeat has a separate `memory.priority` report. A completed evaluation supplies `scores`, `lead`, `selected`, `postponed` and `without_experience`. A lead of null means there is no runner-up. The four statuses distinguish selection, unresolved competition, no candidates and deferral. A deferred report is not a choice. The control drops only the direct experience term from the last individual decisions and reapplies eligibility and ranking. Indirect effects in the emotional state and past decisions remain.

The MCP decision tool omits a memory packet containing private deliberation, including its related source identifiers. No private selection is projected to the language model. The normal contact policy runs independently. This experiment creates no tasks, goals, obligations or message reservations.

## Reproduce

Run `python examples/memory_priority.py` with the package installed. Ten synthetic histories use fixed clocks, an isolated SQLite database per run, and explicit emotional appraisals. They include exchanged ratings and subjects, exact and near ties, a return to an earlier interest, an independent release, and a disabled control. Source names are labels only. The exact tie uses a calibrated input to offset differences in state. The result tests a bounded decision rule, not the subjective experience of a person.

See [a personal margin](memory-criteria.md) for the optional experiment with later paired appraisals.
