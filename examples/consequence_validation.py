"""Held-out streams. Compare the two selection rules on identical predictions."""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from consequences import backtest


def validation() -> dict[str, Any]:
    results = {}
    for regime in ("stable", "swap", "equal"):
        totals: Counter[str] = Counter()
        for seed in range(100, 120):
            for row in backtest(regime, seed)["trace"]:
                totals["steps"] += 1
                if row["losses"]:
                    totals.update(row["losses"])
                    totals["scored"] += 1
                a, b = row["predictions"]
                if not a or not b:
                    continue
                totals["comparable"] += 1
                old = None
                for index, p, q in ((1, a, b), (2, b, a)):
                    if p["position"] >= q["position"] + 0.15 and p["objection"] <= q["objection"]:
                        old = index
                for key, preferred in (("fixed", old), ("buffered", row["preferred"])):
                    if preferred is not None:
                        totals[key] += 1
                        better = 2 if regime == "swap" and row["step"] > 150 else 1
                        if regime == "equal" or preferred != better:
                            totals[key + "_unsupported"] += 1
                if regime == "swap" and 150 < row["step"] <= 180:
                    totals["post_change_" + str(row["preferred"])] += 1
        for k in ("forecast", "pooled", "frequency"):
            totals[k] = round(totals[k] / totals["scored"], 6)
        results[regime] = dict(totals)
    return results


if __name__ == "__main__":
    print(json.dumps(validation(), indent=2, sort_keys=True))
