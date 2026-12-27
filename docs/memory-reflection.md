> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

# How an observation can change an earlier appraisal

The optional profile flag `memory_reflection=True` requires `memory_routing`, `memory_coordinator` and `memory_reappraisal`. It defaults to false. It can append a second emotional interpretation without an `interpret_memory` request. It never rewrites an observation, alters a scene, sends a message or runs a second text appraisal. A later heartbeat can use the updated version under the [ordinary contact rules](memory-reappraisal.md).

## Two routes

**Explicit corrections.** Register incoming sources normally. For example, the observer hears “Мы отменили вечернее чтение.” and later “На самом деле мы не отменили вечернее чтение, а перенесли его в другой зал.” The host confirms receipt of these statements. This does not establish what happened outside the conversation. The observer's first-person response to hearing the claim is the only object of revision.

The rule accepts short first-person plural statements with a limited list of Russian and English verbs. It requires a correction marker and a polarity change on the exact normalized proposition, including its object. The full grammar lives in `reflection.py`. A scope- and author-specific equality key is kept in the cue index. No raw text is stored by this rule. Matching reads at most two candidates and only loads the full history when exactly one matches. Repeated identical claims from distinct events are ambiguous. The correction path only links observations indexed while the option was enabled. Reports, imagined events and unmarked changes of place do not count as corrections.

**Observed outcomes.** An already registered expectation connects an earlier observation to a distinct, verified outcome. Compare its saved forecast p with y = 1 for occurrence and y = 0 for non-occurrence. If |y − p| exceeds 0.5, the discrepancy can trigger a review. A smaller error leaves the appraisal alone. An uninformative forecast of 0.5, a withdrawal or an unknown result cannot trigger a change. The application still supplies ordinary observed outcomes. It cannot pass a revised rating through this route. The first successful revision consumes the observation for automatic review, including across the two routes. Resolving an expectation still updates the existing counts exactly once.

## The experimental rule

Let v be the original signed rating, r the later independently recorded response, and w the absolute prediction error or 1 for an exact correction. For a conflicting response the new rating is v + 0.5 × w × (r − v). Without a signed response, a verified contradiction can attenuate the original rating toward zero. An emotional note without a usable rating, such as concern, defers the review. A same-direction response preserves the original. A negative answer to a prediction has no fixed emotional direction.

Only an active automatic version 1 is eligible. A withdrawal or later reading cannot be overwritten automatically. The basis must come from the same pair and be strictly later in both observation time and revision order. The factor 0.5 and the threshold are research choices. They do not estimate subjective experience or ground truth.

The return value can contain a private `reflection` decision with `status` equal to `revise`, `keep` or `defer` plus a reason. A revision records the basis, previous rating, route, strength and subsequent response. The new source or scored outcome and the new interpretation share one database transaction and one revision check. Reads, projections and retries do not create evidence. These rules do not automatically reconsider a second time. Manual revisions keep their existing version checks.

## Reproduce

Run `python examples/memory_reflection.py` with the package installed. Five isolated SQLite histories compare the same two appraisals with reflection off and on, a restatement, a different event and the default contact threshold. The first appraisal is fixed at −0.5 and the clarification is neutral. No revised value or target ID is supplied. With the demonstration threshold 0.35, the 17:10 UTC projection changes from reflection to a proposed question. At the default 0.62 threshold there is no message. No real messages or model calls are involved.

For optional review during a later pause, see [Quiet review and choice](memory-revisit.md).
