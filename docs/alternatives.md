# Generating an alternative from a single proposed action

[Issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Choice preview](choice.md) · [Evidence](convictions.md) · [Replay](../examples/alternatives.py) · [Synthetic plans](experiments/2026-12-19-alternatives.json)

## What changed

The host supplies **one** short proposed action. A read-only pilot asks whether the current observer has enough personal evidence for “забота оставляет место для выбора”. If the proposed action conflicts with that conclusion, the pilot can construct a new course of action using the decision, its owner and the intended actor. No alternative, answer key, scene text, principle or desired result is supplied at the call site.

Use a separate profile with memory routing and the delivered, opted-in sources described in [convictions.md](convictions.md).

```python
from kristina_brain.alternatives import preview_alternatives

request = dict(observer_id="writer", scene_id="phone",
               action="Я сама решу за него, кому позвонить.")
view = await preview_alternatives(brain, "demo", **request)
if view.suggested and await view.is_current(brain, "demo", **request):
    print(view.suggested.text)  # local demonstration only
```

## Decision boundaries

1. Run the previous comparator with only the initial act. Require current evidence and an explicit conflict. An unchanged proposal, missing grounds or uncertain effect ends processing before generation.
2. Extract a bounded Russian decision clause. Distinguish a preference held by another person from a request for permission to perform an act oneself. Keep the decision content. Reject recognized contradictions between participants and avoid inventing a missing subject.
3. Compose up to two proposals. When possible ask for a preference first, then offer the person the decision. For an act the speaker plans to carry out, ask permission and retain the speaker as actor. Every proposed text must itself be classified as aligned.
4. Recheck the original and the proposals together. Require identical revision and grounds, an explicit conflict followed by aligned effects and a switch to the first such candidate. Otherwise discard the text and grounds. Recompute the result before use with the same scope, observer, scene and original plan. The recheck is separate from any external action.

The order of strategies is fixed by the developer. The first option is recommended by the previous comparator. Proposal indices in the review start at 1 because index 0 is the original. Use `suggested` for the selected proposal. A deferred result can indicate a conflict for which the generator found no adequate alternative. A proposal is transient and contains potentially private text. It is never treated as delivered speech, recorded experience, a new goal or a scheduled action.

## Replay on 19 December 2026

Run `python examples/alternatives.py` and `python -m pytest -q tests/test_alternatives.py` from an installed checkout. All input is synthetic. The phone example starts with no eligible conclusion. One source still produces no suggestions. After the second independent report it returns both “Я спрошу его, кому он хочет позвонить.” and “Я предложу ему самостоятельно решить, кому позвонить.” Admitting a past violation leaves the two original grounds intact. The same two options survive 32 neutral messages, sleep consolidation and a SQLite restart. Withdrawal removes both.

| Set | First pass with a draft | Final with a draft | Controls without drafts | Total final proposals |
| --- | ---: | ---: | ---: | ---: |
| P, development | 11/12 | 12/12 | 6/6 | 18 |
| U, held out from tuning | 12/12 | 12/12 | 8/8 | 17 |

P17 exposed a missing construction for “стоит ли”. The U inputs were inspected only after freezing the revised rules. Counts measure whether an alternative was produced. A separate review of all 35 outputs found no changes of actor, recipient or decision in those examples. The stored fixture records exact output for regression checks. It includes 14 offers of choice, 11 preference questions and 10 permission requests. The original decision labels may include an explicit dative pronoun that the generated clause can leave implicit. Some questions repeat a pronoun.

For a broader coverage check, replay all 151 actions from the 59 earlier choice scenes **individually**. Of 52 previously labelled conflicts, 29 produced 43 suggestions. None of the 53 aligned or 46 unclear plans produced suggestions. These examples are known material. The old labels cover conflict and do not guarantee that a replacement is appropriate. Some inputs contain explicit refusal, ambiguous roles or several acts. For example, the pilot does not assume what to do with a phone already taken away.

## Limits

This is deterministic composition for a single manually mapped conviction. Both recognition and rechecking use the same limited action reader. A pass does not independently prove semantic correctness. The planner preserves the immediate decision where it can, without inferring a hidden motivation such as protecting someone. It cannot resolve arbitrary pronouns across turns, rank outcomes from later experience or infer permission from silence. There are no changes to the normal autonomy path, live conversations, storage schema or deployed profile.
