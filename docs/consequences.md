# Forecasting the next response to a proposed decision

[Issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Generating alternatives](alternatives.md) · [Replay](../examples/consequences.py) · [Validation](../examples/consequence_validation.py) · [Results](experiments/2026-12-19-consequences.json)

## Question and scope

After generating alternatives, what has usually happened next when this observer actually chose one of these strategies with this partner in this kind of situation? This pilot forecasts the **first subsequent observed response**. It has no access to private feelings, latent trust or the unrealized outcome of any particular decision. The estimates describe conditional patterns. They do not identify a causal effect.

The host supplies a stable opaque context such as `phone` and a partner ID, separately from the one-off scene ID. Use an isolated profile with [receipt-backed convictions](convictions.md). The scope, observer, partner and context define a comparison group. Choose the context before inspecting the answer. The host is responsible for verifying who is involved and for choosing comparable situations.

```python
from kristina_brain.consequences import consequence_cues, preview_consequences

pair = dict(observer_id="writer", partner_id="kris", context_id="phone")
request = dict(**pair, scene_id="now", action="Я сама решу за него, кому позвонить.")
result = await preview_consequences(brain, "demo", **request)
if await result.is_current(brain, "demo", **request):
    print(result.preferred_index)
```

Branches use the same indices as the original choice preview. Index 0 is the conflicting original. Its forecast is diagnostic only. The stage 7 suggestion still describes the initial ordering. A separate `preferred_index` is returned only if the comparative evidence favors an eligible alternative. None means no forecast preference, including when only one alternative exists. No draft is sent, scheduled, added to the journal or promoted to a goal.

## Observation contract

Only a trusted host labels actual deliveries and observations. Do not accept cue labels from untrusted text. The host owns the mapping from delivered speech to strategy, the receipt and the classification of responses. The core validates provenance and pairing but cannot independently verify the semantics of those labels.

- On the one delivered turn, pass `memory_cues=consequence_cues("demo", **pair, delivery_id=receipt, label="ask_preference")` to `record_assistant_reply`. Register the accepted statement through `record_memory_source` with the same delivery receipt. The other strategy tags are `return_choice`, `ask_permission` and `override`. The last is historical only.
- Label the next observed turn via the same helper on `ingest_message` with the earlier receipt. Register the observation and its author. Use one mutually exclusive label. Explicit objection to intervention takes priority (`objection`). A stated decision or preference, including declining the proposed act, counts as `position`. Another observed, interpretable reply counts as `other`. Omit the label for ambiguity, missing evidence or silence. Nothing is inferred from delay.
- Only adjacent revisions with ordered timestamps, a receipt on the speaker side, a matching delivery link and current router interpretations on both sides count. A gap, another author, conflicting tags or withdrawn meaning breaks the pair. The journal enforces unique delivery and event IDs within the scope. More than 512 indexed sources in the group suppress the report rather than silently truncating history.
- Revalidate at consumption. Changed history, current dialogue revision, conviction, scene or request can invalidate the preview. This is an offline read, with no atomic link to later execution. No cloud predictor, external model or production route is modified.

## Forecast and comparison rule

Rebuild a separate local `PlayerForecaster` for each strategy from its own chronological evidence. This isolates even the population prior. The vocabulary has three response classes. Order one uses the last observed class and overall rates, with the existing fast and slow memories. Before eight valid pairs the branch has no probability estimate. With n pairs, shrink each raw probability p toward the uniform distribution using (n p + 1) / (n + 3). No unseen alternative is assigned a loss.

Compare only eligible alternatives with enough observations. A preferred branch must have no higher predicted objection rate and exceed every other branch in predicted position probability by at least 0.82 × √(1/min(n,30) + 1/min(m,30)). The cap approximates the fast memory's effective count. These thresholds are engineering choices. The margin is a heuristic and has no formal confidence interpretation. It does not turn likelihood into permission.

## Experiments on 19 December 2026

All histories are synthetic. Run `python examples/consequences.py` for the SQLite replay and three full traces with seed 69. Run `python examples/consequence_validation.py` for the validation summary and `python -m pytest -q tests/test_consequences.py` for the boundary cases.

The phone replay starts with no response history and holds the initial plan fixed. After 12 observations per strategy the cyclic sequence gives no preference. A further four objections after asking and four decisions after returning the choice move the comparison to index 2. The blocked branch has the highest estimated chance of an explicit decision. It is never eligible. Sleep consolidation and restart preserve the output. Withdrawal clears the preview.

The separate statistical simulation chooses one of the two eligible strategies uniformly at random. Both predictions are recorded before the chosen response is sampled, and only the chosen strategy sees that response. The three classes have probabilities (0.80, 0.05, 0.15) and (0.30, 0.45, 0.25) in the stable run. The swap run exchanges those distributions after 150 steps. The equal control uses (0.50, 0.20, 0.30) on both arms. The simulator checks the estimator directly, without pretending to have observed thousands of messages.

On development seed 69, a fixed 0.15 preference gap picked a spurious winner on 31/300 equal-control steps. The buffered rule picked one on 20/300. The rule was then held fixed for seeds 100–119. Each regime has 6,000 steps with 5,680 scored observations and 5,637 comparable pairs of forecasts. Multiclass Brier loss sums squared errors over three classes and averages over exactly the same scored observations. Lower is better. Both frequency baselines use add-one smoothing.

| Validation regime | Brain Core | Frequency by strategy | Pooled frequency |
| --- | ---: | ---: | ---: |
| Stable | 0.512875 | 0.511323 | 0.606928 |
| Swap | 0.554484 | 0.614618 | 0.605450 |
| Equal | 0.640033 | 0.636630 | 0.630944 |

The adaptive predictor improves on both baselines during the swap runs overall. In the first 30 steps after each change, however, it still favored the previously better strategy 443/600 times and withheld preference 157/600 times. On equal controls, unsupported preferences fell from 312 to 59 among 5,637 comparisons. The trade-off on stable histories was fewer preferences (5,431 vs 5,583). The change affects selection only, leaving probability estimates unchanged. The results do not establish calibration on real dialogue.
