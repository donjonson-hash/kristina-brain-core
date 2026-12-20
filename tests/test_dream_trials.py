"""Check cue leakage and operator-only metadata across the two blinded passes."""
from collections import Counter, defaultdict
from pathlib import Path

import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import dream_trials

    return dream_trials


def test_balanced_blocks_and_matched_followups_do_not_leak_the_prompt(pilot):
    plan = pilot.prepare()
    assert plan == pilot.prepare()
    assert len(plan.payloads) == len(plan.operator) == 504
    arms, pairs = defaultdict(set), defaultdict(list)
    for key, meta in plan.operator.items():
        data = plan.payloads[key]
        parent, arm = meta["parent"], meta["arm"]
        if parent is None:
            arms[data["seed"]].add(arm)
            assert ("message" in data) == (arm == "prompted")
            if arm == "quiet":
                assert set(data) == {"seed", "max_tokens"}
            elif arm == "neutral":
                assert set(data) == {"seed", "max_tokens", "observation"} and data["observation"] in pilot.OBSERVATIONS
        else:
            assert "message" not in data and data.get("observation") not in pilot.OBSERVATIONS
            assert data["seed"] == plan.payloads[parent]["seed"] + {10: 100, 30: 200, 60: 300}[meta["minutes"]]
            pairs[parent, meta["minutes"]].append((data, meta["trace_from"]))
    assert len(arms) == 24 and all(group == {"quiet", "neutral", "prompted"} for group in arms.values())
    assert len(pairs) == 216
    for (parent, _), ((left, a), (right, b)) in pairs.items():
        assert left == right and {a, b} == {None, parent}


def test_blind_join_keeps_no_response_distinct_from_missing_or_failed(pilot):
    plan = pilot.prepare()
    statuses = ("text", "skip", "error", "silence")
    results = {k: pilot.Outcome(status, "example" if status == "text" else "")
               for k, status in zip(plan.operator, statuses * 126, strict=True)}
    with pytest.raises(ValueError):
        pilot.blind(plan, {}, seed=41)
    for paired, size in ((False, 72), (True, 432)):
        deck, private = pilot.blind(plan, results, seed=41, paired=paired)
        assert len(deck) == len(private) == size
        assert Counter(x["status"] for x in private.values()) == {s: size // 4 for s in statuses}
        for row in deck:
            assert set(row) == ({"code", "text", "first"} if paired else {"code", "text"})
            key = private[row["code"]]["trial"]
            assert row["text"] == results[key].text
            if paired:
                assert row["first"] == results[plan.operator[key]["parent"]].text
    results[next(iter(results))] = pilot.Outcome("text", "example", retrieved=True)
    with pytest.raises(ValueError, match="trace unavailable"):
        pilot.blind(plan, results, seed=41, paired=True)
