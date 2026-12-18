# First and latest statements about a work

[Autonomous memory, stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · Experimental local Python API

An author can rewrite a story while retaining the history of what she said about each draft. If the first delivered statement mentions two cups, a later edit mentions twelve and a recollection says twenty-three, the first statement still mentions two. The manuscript requires its own evidence.

## When to attach a link

The host authenticates the relationship and observer, verifies delivery and supplies a stable opaque work ID. It must have witnessed a creation or edit in the authoring workflow. A title, a similar sentence, a later claim of priority or an empty database cannot establish an original. A host can use a stable artifact ID. Saving a mutable artifact alone supplies no revision link.

| Event at the host | Argument to record_memory_source |
| --- | --- |
| Author delivered a statement with the original creation | `WorkRevision(work_id=work, previous=None)` |
| Author delivered a statement with an edit | `WorkRevision(work_id=work, previous=opened.latest.ref)` |
| Dream, speculation, ordinary statement, retelling or no known predecessor | Omit the argument. Keep the actual kind and author. |

Explicit null declares a witnessed original. Omitting the entire argument leaves the source unlinked. The core cannot distinguish an unmarked retelling from a genuine draft if a caller falsely labels the event. Never infer an original by default, including on upgrade or reset.

See [inferring creative events from replies](authoring.md) for a separate offline experiment when authoring events are unavailable. Its tentative readings never supply a witnessed revision.

## Recording and reading

Enable `memory_routing=True` before the relevant turns. After each accepted, delivered assistant reply, register its [source](memory-sources.md) before making other projections. The following calls occur at separate points in the host workflow.

```python
from kristina_brain import WorkRevision

# At creation, after delivery of the first statement
await brain.record_memory_source(
    scope, source=first_source, work_revision=WorkRevision(work_id=work, previous=None),
)

# When the author opens the work for editing, retain this exact base
opened = await brain.work_versions(scope, observer_id=observer, work_id=work)
if opened.status == "ok" and opened.latest:
    base = opened.latest.ref

    # After delivering the later statement, use the retained base
    await brain.record_memory_source(
        scope, source=edit_source, work_revision=WorkRevision(work_id=work, previous=base),
    )
```

- Only an observer's own delivered `reply/statement` can carry a link. The reference includes the source ID, dialogue revision and scope hash. The hash disambiguates coincident local IDs. Authorization still belongs to the host.
- Each work has a single revision chain per relationship. A stale base, missing parent, second original, conflicting clock or attempt to relabel an existing source raises `ExpectationConflict`. Review the conflict without repeating delivery or silently changing the base. An identical retry returns `applied=False`.
- The link, source and private index cues commit together using the existing memory revision check in SQLite and PostgreSQL. No new table, migration, model call, HTTP endpoint or background worker is required. Ordinary source records retain their existing shape. Upgrade all writers before enabling the feature. No backfill is attempted.
- `brain.work_versions` returns `first` and `latest` for an active work. They coincide until the first edit. Each entry includes its reference, source and predecessor. The two indexed lookups retrieve at most four source rows, independent of the 20-message window. A withdrawn endpoint blocks the result. An intermediate revision remains a structural link only. Avoid quoting it without checking its own visibility.
- An unavailable or stale view contains no quote. Resolve both endpoints against the host's journal, verify visibility, ownership and exact bytes, and call `await view.is_current(brain, scope)` after resolution. If the host history or memory changed, discard the result. No lock is held through delivery. A scoped reset removes the links with the other journal entries.

Run `python examples/work_revisions.py` for a synthetic demonstration across 24 intervening replies, a dream, a retelling, consolidation and a restart. The [example](../examples/work_revisions.py) also shows how to avoid repeating a visible quote or truncating an overly long one. These checks emit no messages.

## Retrieval experiment, 18 December 2026

[Case-level results](experiments/2026-12-18-work-revisions.csv) · [Earlier source monitor](https://github.com/donjonson-hash/kristina-brain-core/pull/73)

The score counts exact original statements included in the input for questions about a known first version. C uses chronology, D4 uses the earlier source monitor and its Russian example, E uses linked editions. C and D4 search text alone. E receives additional metadata at write time. The synthetic editor emits create and edit events for the corresponding fixture turns. Each story has one known work. The editor is discarded before the question. If the first turn is absent, the edit has no base and remains unlinked. No target value or answer goes into the lookup.

| Panel | C | D4 | E | E uncertainty when original missing | E preserved D4 on other questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 92 previously inspected histories | 33/44 | 41/44 | 43/44 | 26/26 | 22/22 |
| 24 fresh histories | 10/12 | 0/12 | 10/12 | 6/6 | 6/6 |

- All 368 earlier A–D inputs for the known histories matched the previous capture. U05 and U13 now include the original. The new panel often introduces a work in natural prose without explicitly calling it a first draft. D4 was especially sensitive to those introductions.
- We kept D4's question classifier unchanged. U10, X09 and X16 bypassed the early-version route. Their sources survived, but the question did not trigger the lookup.
- Each alternative kept the system message, last 20 messages and question unchanged. The extra user data block held at most 240 characters of evidence. The shadow switch returned the stock input. The host and core database contents were unchanged by comparison.
- E matched C on the fresh panel. There is no demonstrated gain over C on new language. This measures selection given trusted creation and edit events. It does not establish that free-form chat can supply those events or that an LLM will answer accurately.

The fresh fixture SHA-256 is `104d2696d80fb69f0f1c3637b1e8defdcdc260d25608744463bca9ea34143ca9`. Keep the pilot off. The next experiment should withhold writing-event labels and test capture, work identity, question routing and answer attribution separately.
