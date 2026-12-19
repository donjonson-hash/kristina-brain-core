# Considering a future change of mind

Stage 20 of #69, opt-in and read-only. See [the example](../examples/future_self.py) and
[18 independent cases](experiments/2026-12-19-future-self.json).

How much room will this reply leave if the speaker later wants something else?
A promise to give advance notice may preserve an honest exit, even when a promise
to stay for the season would rule it out. Neither receives a higher score. A person
may choose a demanding promise. An unavailable exit may also predate the decision.

## Before delivery

1. Supply a fresh immutable Question. The present aim is an optional ID supplied by
   the agent for this decision. A missing aim stays unknown. Do not derive it from
   an ideal, partner request, observed habit or a later explanation.
2. Provide candidate replies, the aims each serves, and alternative worlds. A path is a
   whole feasible course of action in that world. Its actions are the requirements
   it satisfies (including by not triggering a duty such as notice before departure).
   Mark whether it would let the speaker change course. Encode distinct times or
   beneficiaries in distinct requirement IDs. Use complete paths through the horizon
   of a promise, including performance earlier in the story. Worlds are separate
   hypotheses, not successive writes, probabilities or observed outcomes.
3. Call preview_future with the full stage 19 decision journal, exact writings and
   delivery ID to Pledge mapping for the observer. Only status ok permits comparison.
   The view retains the private stage 19 portrait for the caller, including other
   contexts. Do not forward it to a partner. The prior list filters by partner and
   topic after all receipts have been checked. This is a local question, not a global
   resource scheduler. Include relevant external constraints in the feasible paths.
4. Compare serves_now with the paths preserved across worlds. The host may add more
   alternatives, wait, ask about an unknown condition or choose freely. No ordering
   or automatic selection is intended. Recheck is_current with the latest question
   and journals immediately before using a result. Serialize delivery per scope.
5. Only for the selected reply call View.delivery with its exact text and fresh ID.
   Attach the cues to the actual delivered reply, then retain the exact writing and
   any returned Pledge in the host journal. A preview never registers a promise.
   An undelivered attempt must not enter the journal. Changing circumstances require
   another preview. This API does not send, execute, fulfill, expire or release promises.

## Contract and limits

Only the narrow stage 19 single-statement forms are supported. An explicit promise
has one host-reviewed Term (action, optional positive condition expressed with
«если»). The basic syntax check rejects mismatches between that clause and the term.
It does not understand arbitrary Russian, verify the meaning of IDs, or split paragraphs.
A limit and a conditional intention without an explicit promise add no binding term
in this experiment. Keep ambiguous cases outside this grammar for clarification.
Condition IDs stand for logically independent predicates. Model dependencies as
separate fully specified worlds. Missing evidence is neither permission nor refusal.

In each world, before and safe report paths covering all prior and all resulting
obligations respectively, even if every unknown condition holds. possible_before and
possible instead require only unconditional and known active terms. These two bounds
are exact for positive independent conditions. lost lists newly removed robust paths,
which may still be possible. pending names the unknowns. A change is open when a
robust path permits it, uncertain when only a possible path does, closed when
every modeled change would break a commitment, and unavailable when no change was
offered by the world. Empty possible means no supplied path can honour all active
terms. Compare the baseline before attributing the problem to the new proposal.
There is no automatic waiver. A fresh discussion or additional path may be needed.

The host is responsible for semantic annotations, complete tagged records and
authentic delivery. Cue digests bind scope, speaker, recipient, topic, term, words,
turn and delivery ID against accidental substitution. They are not authentication.
An unbound legacy promise in the stage 19 history blocks comparison rather than
guessing a recipient. Missing or altered receipts, stale snapshots and disabled
routing produce no options. Replay includes every tagged writing and every prior pledge in the observer's journal.
Changing an ideal or a present aim never erases an earlier duty. For explicit renegotiation
and reported outcomes see [stage 21](promises.md). No production wiring or migration.

## Reproduce

From a checkout with the dev extras installed, run

    python -m pytest -q tests/test_future_self.py
    PYTHONPATH=src python examples/future_self.py

The eight snapshots use scripted inputs in a temporary SQLite database. The last
one replays two promises after 32 unrelated messages, consolidation, a restart
and a simulated clock jump to day 100, with the exact host journal restored.
