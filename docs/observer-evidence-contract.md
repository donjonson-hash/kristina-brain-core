# Evidence across an application boundary

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · C

This contract covers journaled relationships with memory routing enabled.
The application must authenticate the speaker, classify the evidence and
retain the original text and transport receipts. The core checks the records
it receives. No application adapter or external sender runs in these tests.

## What the core checks

| Evidence | Established by the current implementation |
| --- | --- |
| [Source](memory-sources.md) | The journal binds a relationship to one observer while its source heads exist. A new source must match the latest eligible turn on its channel. An exact retry has no additional effect. A conflicting source is rejected. |
| [Incoming report](outcome-evidence.md) | A `reported` claim can open an expectation. It cannot score either outcome or establish a goal effect. A fresh `observed` or `confirmed` event is required for scoring. The host must verify that it addresses the particular question. |
| [Outreach](proactive-delivery.md) | A reservation alone earns no response credit. For a reserved send, confirmation binds the reservation to one delivery ID. Replaying that pair cannot credit a second response. |
| [Decision](marcel-cycle.md) | A recorded statement can leave `review_decision` at `unexecuted`. Execution requires a separate linked `confirmed` observation from the specified partner. Later effects have their own sources. |
| [Commitment](promises.md) | An external event in commitment replay requires a matching, confirmed partner source. A reported trigger cannot establish that a condition was met. Missing evidence cannot prove a breach. |

## Required of an adapter before connection

1. Bind the authenticated tenant, character, relationship and observer to
   the scope. Keep a separate scope for each observer. After reset discard
   outstanding projections and reject receipts from the old journal.
2. Keep a durable mapping from the original channel, event ID, source ID,
   author, timestamp and content digest to the core scope, source ID, event
   ID and assigned revision. Verify the original and digest on replay. Keep
   the provider receipt and any reservation ID with the same outbound job.
3. For new statements used in clause, promise or dignity replay, choose a
   stable delivery key `d` and use `source_id = event_id = "reply." + d`,
   `delivery_id = d`, `channel = "reply"`, `kind = "statement"` and
   `author_id = observer_id`. For external promise or dignity events use
   matching source and event IDs and no delivery ID. General memory sources
   allow distinct IDs. Retain legacy mappings outside the core. Never insert
   a second copy of a turn to satisfy a stricter reader. The dignity reader
   rejects mixed promise and dignity cues. Defer that combined reading until
   it supports a shared source.
4. Recheck the source and current decision before sending. After a definite
   failure cancel any reservation. On an unknown result reconcile with the
   provider. After a successful send and local crash, retry local recording
   with the saved IDs. Do not send the text again. An accepted dialogue
   turn cannot stand in for the provider receipt.
5. Preserve each claim's origin. Confirmation that a person said something
   establishes authorship only. If a reader needs stronger evidence, abstain
   until that evidence arrives. Keep an incomplete, stale or unverified
   replay out of decisions and learning.

## Synthetic acceptance case

In scope `guide.g7`, observer `guide` receives event `in.1` from `guest`
claiming the train arrived. The host registers `reported`. The arrival
question stays open even if the transport authenticates the guest. A later
station observation `in.2` can resolve the expectation after the host checks
the train and date. The station cannot confirm a promise on the guest's
behalf. Reading from another observer's scope must expose neither record.

For a reserved outbound reply `reply.d7`, simulate a crash after provider
acceptance. Recover with the original receipt, then repeat recovery. Verify
one send, one local source, at most one credited response and no inferred
execution. Repeat with cancellation before sending and expect zero
deliveries and zero credit. These are host acceptance checks. Atomicity
across the provider, outbox and core remains the adapter's responsibility.

Run the existing core controls from the repository root.

```sh
python -m pytest -q tests/test_memory_sources.py tests/test_outcome_origins.py \
    tests/test_proactive_delivery.py tests/test_reflection.py tests/test_promises.py \
    tests/test_marcel_promises.py tests/test_dignity.py
```

## Long histories and freshness

The state store selects a scope, exact cue and observer before applying a page
size of 64. Each page resumes after the last pair of dialogue revision and
source ID. This preserves tied revisions in imported archives. The old cue
format remains valid. No migration or extra copy of a decision is needed.

Receipts still cover the entire matching history, including acts outside the
90-day tendency window. The observer's own unanswered promises and revisions
are replayed before selecting a partner and topic. The history is assembled
in memory. The page size bounds individual queries, while memory use and
verification time still grow with the journal. Domain rules such as the two
responses for a local priority and the separate forecasting limits still apply.

A source view can become stale after a new dialogue turn even before the host
registers its source. A withdrawal can also change the memory revision without
a new turn. Revalidate after resolving text and before use. On restart, restore
the replay clock before checking a receipt. A future-dated decision or outcome
cannot support a current review.

Run `pytest -q tests/test_observer_page.py tests/test_long_decision_history.py
tests/test_promises.py tests/test_decision_bridge.py` in a development checkout.
The storage test uses a mixed archive and runs on PostgreSQL when
`TEST_DATABASE_URL` is set. The end-to-end SQLite test reads a single writer
and an independent empty journal at 64, 65 and 120 decisions, then verifies the
oldest promise and the original priority evidence after sleep and restart.
