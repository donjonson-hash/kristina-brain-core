# One decision and one recorded reply

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · B ·
[Offline rehearsal](../examples/marcel_cycle.py) · [Commitment controls](../examples/marcel_promises.py)

A visitor asks whether the speaker will wait ten years. The speaker declines
that promise, undertakes to explain a departure and conditions a visit on
permission. What survives if the host restarts before any further evidence?

Run from a development checkout with the package installed.

```sh
python examples/marcel_cycle.py
python -m pytest -q tests/test_marcel_cycle.py tests/test_decision_bridge.py \
    tests/test_priority_trace.py tests/test_marcel_promises.py
```

The fixture uses invented dialogue, fixed times, a temporary SQLite database
and a separate host receipt. It calls no language model or outbound transport.
No background integration or default engine behavior is enabled. The
observations and confirmations below are test inputs in the fixture's own
world. Never copy them into a live memory or use them to train a live model.

## What the run demonstrates

1. **Observation and alternatives.** The host records a question, reads
   the speaker's earlier grounds and tests a proposed intervention. Stage 7
   generates two alternatives. One asks about the other person's preference.
   The second leaves the decision with that person. Stage 8 has eight
   previous response pairs only for the second strategy. It forecasts a
   response for that strategy and abstains from ranking both.
2. **Choice.** The host explicitly associates the second strategy with the
   plan to speak honestly. Response probabilities never set the value scores.
   The stage 12 fixture gives a reassuring promise a projected gain in
   closeness and a loss in honesty. The frank alternative reverses the two
   effects. The other two axes remain equal. These assumptions deliberately
   make the priority order observable. They can be wrong in real life.
3. **Reasons at the time.** Two earlier test decisions on different days,
   their confirmations and their costs support a local question. A scripted
   statement reverses the general order for this relationship and context.
   The general comparison recommends the promise. The local comparison
   recommends the frank answer. Stage 13 records both the original and
   effective priorities, decisive edge, version and source references. The
   test reconstructs a selected plan. It cannot establish why a real speaker
   chose a particular sentence.
4. **One reply.** The host attaches the forecast, decision, association and
   clause references to one accepted turn and one source. One transaction
   covers the local reply and source. The original words and host records
   are separate from the database. After sleep, reopening the store and
   retrying adds zero dialogue turns. Without an observed response or a
   separate execution confirmation, the forecast remains unverified and
   the decision has no proven execution.
5. **Isolated continuation.** In a copy, a new response requests listening.
   Stages 9–11 recover the original prediction, verify the response and
   recognize a current request. A single request creates no recurring
   preference. Confirmation of the frank answer and evidence about honesty
   produce a partial outcome. The other three effects remain unknown.
   Confirming the answer does not confirm a later visit.

The [private doubt rehearsal](private-doubt.md) explores a later change of mind without revising the recorded choice.

## Five readings of the same source

The host selects exact non-overlapping excerpts. A narrow wording check
rejects unsupported forms for commitments. This is a test of retention and
verification with human annotations. It does not extract arbitrary promises.

| Fragment | Reading on replay |
| --- | --- |
| Ten years | A boundary. There is no obligation to wait. |
| Explanation | An active undertaking. Explaining the choice and confirming fulfillment are separate events. |
| Letters | Retain the wording without inventing dates or a schedule. |
| Visit | Preserve the original condition. A confirmed trigger makes performance eligible for verification. |
| Phone call | Retain the wording. The multi-part condition has no automated adjudication in this exercise. |

After 36 simulated days, five independent copies exercise silence, a permitted
and fulfilled visit, proposing and accepting a replacement, explanation and
confirmation, and an unconfirmed report. Every branch reopens its own store
one day later. Silence supplies no breach. A proposal alone leaves the old
term in place. After acceptance the original and current terms are both
available. A reported trigger yields an unverified branch with no trusted
projection.

## Integration limits

- Use `prepare_decision(..., priority=view, history=history)` for a verified
  local order. Legacy decisions still verify without the optional trace.
  Withdrawing a later preference does not erase the basis of an earlier
  choice. Withdrawing the evidence itself invalidates verification.
- `bind_alternative` needs a current view, an explicit eligible index, matching
  plan and decision. A host may decline to map or deliver. The example
  also binds the latest partner observation by source ID. Store
  `DecisionBridge` and `Decision` together. Use `is_recorded` after restart.
  A seal detects disagreement with recorded inputs. It cannot authenticate
  the external sender or prove the interpretation of a text.
- The host keeps the original reply and annotations so the clause seal
  can be verified. This rehearsal uses one composite statement per observer
  event stream. A partial journal cannot authorize a conclusion. More than
  one statement per stream, long histories and observer isolation require
  further integration tests before use outside this fixture.
- All continuation branches use closed local database copies. This is a
  single-writer rehearsal with no claim of atomicity across the host file,
  a database and an external transport. A missing receipt or inconsistent
  source stops verification. The full experiment is opt-in.
