# Reviewing forecast errors without revising a conviction

[Issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Forecasts](consequences.md) · [Replay](../examples/forecast_review.py) · [Panel](experiments/2026-12-19-forecast-review.json)

## Two different questions

The Brier loss describes an individual mismatch. A diagnostic label describes a sequence of observations from one strategy. A surprising response alone cannot identify a cause. Even a sustained change in that sequence might reflect an unrecorded circumstance. The pilot does not infer intentions, identity, trust, blame or a permanent change in a person.

## Integrating the isolated pilot

Use the same trusted host, receipt-backed memory and enabled profile as for [consequences](consequences.md). The stable context groups comparable decisions. A separate condition is an opaque description of circumstances **known before** the action, such as a private conversation or a group setting. Do not derive it from the response. Use one observer, partner and context throughout each comparison.

```python
from kristina_brain.forecast_review import prepare_forecast, review_forecast

pair = dict(observer_id="writer", partner_id="kris", context_id="phone")
identity = dict(**pair, scene_id="scene25", delivery_id="d25")
ticket = await prepare_forecast(
    brain, "demo", **identity, condition_id="ordinary", selected_index=2,
    action="Я сама решу за него, кому позвонить.",
)
```

1. Reserve an opaque delivery ID. Call the preparation function for the one selected, eligible alternative before dispatch. Preparation is read-only. If it returns None, no review is available. Index 0 is never eligible. The host owns the choice and actual delivery.
2. For an actual matching delivery, pass `memory_cues=list(ticket.cues)` to the existing reply path. Register its statement and the exact receipt. For the immediate observed reply, use the normal stage 8 response cues with that receipt and the observed author. The example contains the complete SQLite sequence. Missing or unclassifiable replies are unscored.
3. Call `result = await review_forecast(brain, "demo", **identity)`. Require `result.status == "ok"` and revalidate with `await result.is_current(brain, "demo", **identity)` before using the result. The last item of `result.evidence` is the observed response. Cold starts can have a verified ticket without a numeric prediction or loss. The report is retrospective. Its availability does not authorize another action.
4. A commitment binds the forecast rounded to 12 decimals, ordered prior source pairs and response labels, strategy, observer group, scoped scene and condition hashes, receipt and pre-action dialogue revision. The reader reconstructs predictions from the prefix, verifies the commitment and stops at the requested receipt. The digest detects mismatches under a trusted host. It is not an authentication mechanism. A model change that prevents an exact replay makes the old forecast unavailable.
5. An unverified target returns no diagnosis. Earlier uncommitted evidence can inform the old predictor but cannot be counted as issued forecasts. Only the contiguous verified suffix is used for diagnosis. The existing 512-source limit, source checks and scope reset still apply. The reads have no side effects. Only the host's normal recording of turns writes memory.

## Diagnostic criteria

A minimum of 18 verified pairs and 10 scored forecasts applies. Each comparison model sees the observation only after it makes its own prediction. The comparison score is mean multiclass Brier loss of the issued forecast minus the comparator loss. Positive values favor the comparator. All numerical thresholds below are pilot heuristics.

| Hypothesis | Evidence required |
| --- | --- |
| Recorded circumstances matter | Two recorded conditions with at least six observations each. Require a return such as A, B, A with at least four consecutive observations per block. The two A distributions must be close (maximum class difference at most 0.35), and both differ from B by at least 0.50. Require overall separation at least 0.50 and a prequential gain of at least 0.07 from conditioning. A single transition is confounded with time. |
| Response pattern shifted | One recorded condition. Compare a single class distribution with two segments using integrated Dirichlet(1,1,1) log probabilities. Penalize the best split by the log of the number searched. Require separation of 0.55, a penalized score at least log(10), at least eight observations on either side and support in the latest eight. Competing substantial shifts block the label. |
| Predictor may miss structure | One recorded condition, no supported shift, at least 16 scored forecasts and similar distributions in the two halves. A smoothed frequency or two-step predictor must beat the current model in both halves with overall gain at least 0.06. |
| Uncertain | Not enough evidence, multiple plausible explanations, mixed transitions or no clear signal. |

These are hypotheses about observed sequences. There is no automatic switch of forecast model, learned threshold, personality update, conviction withdrawal or live action.

## Results on 19 December 2026

Run `python examples/forecast_review.py` and `python -m pytest -q tests/test_forecast_review.py` from an installed checkout. All data are synthetic. The phone replay records 32 receipt-backed pairs, consolidates memory and restarts SQLite. The first 24 responses state a position, followed by eight objections. At step 25 the probability assigned to an objection was 3.73%. Loss was 1.7844 on the 0–2 scale. The review withheld attribution. By step 32, the predicted probability was 83.48% and loss 0.0466. The series now supported a shift after step 24. The review did not change the earlier forecast.

The first version matched all 16 independent scenario labels. Two adversarial examples exposed false confidence after a single return to context and after a second shift. The stricter rule matched 15/16 on replay. E16 has six new responses after 44 identical earlier ones. The reference expects a shift. The pilot waits for eight observations after the estimated change point.

After fixing the rule, 100 fresh seeds (200–299) per regime generated 600 histories of 64 outcomes. The simulator evaluates the final prefix of each history. The first three regimes include 15% label noise. The two-step pattern was detected in 81/100 histories with 19 abstentions. The imposed sustained shift and recurring context were each identified in 100/100. All 300 controls were left uncertain, including stationary noise, a single context switch coinciding with a response change, and one isolated objection. These are deliberately structured simulations, not estimates of real conversation accuracy.
