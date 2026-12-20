"""Exploratory price ablation after unmasking. The primary forecast file stays fixed."""
import asyncio
import json

from intention_cost import Prices, load, trial


async def replay():
    frozen = load("forecasts")["blind"]
    runs = {}
    for case in load("prefixes"):
        name = case["id"]
        row, _ = await trial(case["past"], rates=[Prices(1e-9, 2e-9), Prices(), Prices(0.002, 0.004)])
        if row["arms"][1] != frozen[name]["arms"][0] or row["probabilities"] != frozen[name]["probabilities"]:
            raise RuntimeError("primary forecast changed")
        runs[name] = [arm["operation"] for arm in row["arms"]]

    outcomes = {case["id"]: case["next"] for case in load("outcomes")}
    report = []
    for i, label in enumerate(("near_zero", "original", "double")):
        errors = [(frozen[key]["probabilities"][ops[i]] - outcomes[key]) ** 2 for key, ops in runs.items()]
        report.append({"prices": label, "adopted": sum(ops[i] != "defer" for ops in runs.values()),
                       "brier": round(sum(errors) / len(errors), 6)})
    return {"exploratory": report, "decisions": runs}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
