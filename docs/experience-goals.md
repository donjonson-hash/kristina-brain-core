# Goals from experience

A shop has one dose on its shelf. In the last two visits, the guest asked for a second dose both times. The probability of needing it again is now 3/4 with the existing Beta(1,1) estimate. Serving that request is worth 2 units to the shopkeeper and preparing a dose costs 1. The expected gain is 0.5. If the guest never asked for a third dose, the core stops at two. A guest who only requested one dose leaves the same shopkeeper waiting.

The application chooses the metrics, units, preferences, deadlines and legal actions for a scene. The core chooses one objective within that space. There is no role list in the planner. It has no access to dialogue text, a model, a message sender or the game loop. The host enforces permissions and owns any side effects.

In a journaled relationship, [register an observed or confirmed source](outcome-evidence.md) before each goal transition, including execution receipts and effects. Resolve any `review_required` flag on historical counts before planning.

## Describe a scene

Use a persistent scope per character and relationship. Ingest observed events and use [expectations](../README.md#learning-from-delayed-outcomes-1140) to record outcomes before planning. For demand, count requests even if the shop ran out. Use new event IDs for each visit. The signal at position `i` in `keys` means that level `i + 1` was needed.

```python
offers = [{
    "metric": "stock",
    "level": 1,
    "keys": ["asks-1", "asks-2", "asks-3"],
    "value": 2.0,
    "deadline": 18,
    "actions": [
        {"name": "brew", "cost": 1.0, "limit": 2},
        {"name": "trade", "cost": 1.25, "limit": 1},
    ],
}]
await brain.ingest_message(scope_id=scope, event_id="evening", user_input="Inventory checked")
decision = await brain.consider_goals(scope, event_id="evening", tick=8, opportunities=offers)
```

Supply all the opportunities on every check. Omitting the active metric, changing its keys or changing its deadline cancels the old context. The interface rejects a supplied target. A character may have at most one active goal in each scope.

- A snapshot holds up to 8 unique metrics. Each has 1–16 ordered, distinct keys, a current integer level from 0 through the number of keys and up to 8 uniquely named methods. A binary metric uses one key and levels 0 and 1. Use opaque identifiers matching `[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}`.
- Each method can raise the metric by one unit in one simulation step. Its integer `limit` counts available uses. Supply independent limits and account for shared resources before offering a method. The host can remove all methods. No resources are reserved for later steps.
- Costs and per-unit values are finite numbers from 0 to 1,000,000. Ticks, limits and deadlines are integers from 0 to 2^53 − 1. Simulation time never moves backwards within a journal. A change can be observed on the deadline. A new step must start earlier.
- For each metric the core tries the cheapest remaining method first, breaking ties by name. It stops at the first level with no retained positive evidence, nonpositive expected gain, insufficient time or capacity. Gain per level is `value * P(need) - cost`. The best sum wins. Ties prefer the current metric, then lexical order. Without a supported improvement the character waits.
- The active goal records its origin, metric, target, deadline, first step, score and supporting outcome event IDs, including contrary observations. The probability uses cumulative counts. Evidence IDs come from the last 64 closed expectations. Pending, unknown and withdrawn predictions provide no positive support.

An action may include [scene requirements](scene-memory.md#check-before-acting) on core 1.16.0+. Each required fact is checked on both proposal and claim. A change to the conditions for the first step requires a new approval.

### Promises

An action may declare the promises it would break. Use the IDs saved with `remember_intention`:

```python
go = {"name": "go_back", "cost": 1.0, "limit": 1, "breaks": [{"intention_id": "vow", "cost": 0.5}]}
```

While that intention is pending, its price is added to the action. An unknown or resolved one costs nothing. The action needs `limit` 0 or 1. Choosing it, or claiming it, does not break the promise. `record_goal_step(executed=True)` does: the intention moves to history with `outcome="broken"` and `broken_by`, whatever the effect turns out to be. Routine history is dropped before broken promises. A promise made after the plan requires a fresh claim.

A decision lists the options that lost in `alternatives` with their scores. To keep words in line with the decision, pass `declared_action` to `record_assistant_reply` (Python only). A reply declared as another action is refused with `contradicts_decision`. The core trusts the declaration and does not interpret the text.

Run `python examples/ferry.py` for a complete scene with restarts. The scene author still supplies the values and prices.

## Run and reconcile a step

Every write follows a fresh, successfully ingested event in the same scope. Use its ID as `event_id`. A planning call can stand alone for observation-only experiments. Use a separate simulation scope so its inbound events do not enter a live conversation.

| Method | Authenticated HTTP route | Parameters after the scope |
| --- | --- | --- |
| `consider_goals` | `POST /v1/goals/consider/{scope_id}` | `event_id`, `tick`, `opportunities`, optional `effect_command_id` |
| `goals` | `GET /v1/goals/{scope_id}` | None |
| `claim_goal` | `POST /v1/goals/claim/{scope_id}` | `goal_id`, `event_id`, `tick`, `opportunities` |
| `record_goal_step` | `POST /v1/goals/step/{scope_id}` | `command_id`, `event_id`, boolean `executed` |

1. Read `active` and `history`. A proposal contains a suggested first action. Only a successful claim with `applied=true` and a **top-level** `command` authorizes one simulation step. The claim may choose a different available method. A revised target has a new goal ID and requires a fresh claim.
2. Deduplicate execution in the host by `command_id`. If a response is lost, read `goals` and match `active.command` against the host's durable action log. The stored command exists for reconciliation. A retry never issues the same command twice. Resolve any outstanding claim before planning again.
3. After a new event, acknowledge execution. Use `executed=false` for a confirmed refusal to execute. It allows a retry under a new command ID. A positive receipt moves the goal to `observing` and blocks another claim.
4. On a later tick inspect the world and call `consider_goals` again. Pass `effect_command_id` only when the host can link the change to that executed command. A matching final step gives `fulfilled`. Reaching the target without that attribution gives `satisfied`. An unchanged level can leave the goal waiting for confirmation. Lost benefit or an expired deadline can end it. The host must provide a fresh inspection for further progress.

The API returns HTTP 409 for stale observations, mismatched IDs or backwards time, and 422 for invalid input. Replaying the latest identical operation on the same event returns `applied=false`. There is no journal write for waiting with no learned counts and no prior goal. Each write request costs one tenant tick.

## Persistence and replay

SQLite and PostgreSQL use the existing expectation row. The last 32 transitions and the active goal are saved with compare-and-swap against the evidence and dialogue revisions. Upgrade every writer to 1.15.0+ before enabling the feature. Older expectation writers can drop the new journal. `clear_expectations` removes the observations, derived goals, decision history and scene memory for that scope. The host manages its own execution log.

Run `python examples/goal_roles.py` from a checkout with the core installed. Each pair sees different confirmed histories followed by 25 identical unrelated events and the same final scene. The example reopens SQLite before planning and again before acting. It checks the evidence IDs, simulated world changes and a control after erasure. Kristina writes a private reference in memory, Bran moves goods into storage and Onyx creates space. These are synthetic environments with no live conversation or outgoing messages.
