> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# When a memory changes a proposed contact

Run `python examples/memory_reappraisal.py` with the package installed. The example uses a temporary SQLite store, a fixed clock and two invented observations. There is no network request or delivery. In this fixture the contact threshold is 0.35 to expose a choice near the boundary. The default profile keeps its original threshold.

Enable `memory_routing`, `memory_coordinator` and `memory_reappraisal` in the profile. The last flag defaults to false. Supply opaque, relationship-local `memory_cues` on ingest and register the source as in [autonomous memory](autonomous-memory.md). Pass relevant cues to `preview_proactive` for a read-only comparison, or to `heartbeat_tick` for an ordinary spontaneous proposal. The coordinator reads before the policy decision. Reconsideration follows the existing contact gates and precedes any slot claim. It does not change learning, calendar reminders, permissions to quote, or the selected intention.

## Evidence and time

An incoming warmth or frustration appraisal can provide a signed intensity for a new emotional version. Other reaction labels have no automatic sign. A report supports a reaction to hearing the report. Its factual status stays reported. Dreams, hypotheses, simulations, outgoing statements and future events cannot supply a numeric observation here.

Use `interpret_memory` for an explicit new version. A revised numeric assessment requires a later observed or confirmed source from the same pair, registered by the time of the change and unused as evidence for this source. The host supplies the assessment and is responsible for its semantic relevance. A withdrawal keeps the history. Neither reading nor replay adds weight. A supporting source used for an active revision is excluded as a second contribution in that packet.

The private `memory.reappraisal` section records source and event IDs, original times, version numbers and evidence. Only directly matched, active readings count. The existing budget is 16 query labels, 32 indexed sources, 7 working items on a tick and up to 8 attempts to obtain a consistent revision. No extra search runs per alternative. Ambiguity, missing ratings or an incomplete selection leave the original action intact. Exhausting revision retries raises a conflict. A revision change detected inside the reservation transaction blocks the claim.

## Experimental rule

Group observations by UTC occurrence time. For each group let p and n be the sums of positive and absolute negative ratings. With F(x) = x / (2 + x), add p × (1 + F(previous raw negative mass)) to the positive accumulator and n × (1 + F(previous raw positive mass)) to the negative accumulator. Update raw totals after the group. Apply F to each finished accumulator to obtain P and N. Their minimum measures how strongly both traces coexist.

For a surviving message with score c and current solitude drive s, compare A = min(1, c × (1 + 0.25 P)) − 0.25 c N with D = min(1, s × (1 + 0.25 N)). Scores are heuristic utilities. The coefficients are experimental. No probability or observed consequence is inferred.

| Condition in priority order | Choice | Reservation |
| --- | --- | --- |
| Prior hold, unavailable reading or no signed mass | Original policy | Original policy |
| A − D below −0.05 | Decline this attempt | None |
| Absolute difference at most 0.05 | Reflect | None |
| A below the profile threshold | Defer | None |
| Otherwise | Keep the proposal | Usual checks |

Reflect and defer do not enqueue work or promise later delivery. The next tick decides again. The `without` map removes each contributing event in turn with all other inputs fixed. It measures the extra decision step only. Past effects already present in the emotional state remain in both arms. Final authority stays with `effective_decision` and a confirmed reservation. Internal IDs and scores belong outside user-facing text.

For optional event-driven revisions without a host-supplied rating, see [Memory reflection](memory-reflection.md).
