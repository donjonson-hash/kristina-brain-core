"""Stage-1 demo report for the player action forecast.

Runs every scripted player through the prequential backtest and prints a JSON report:
log-loss, accuracy and ECE per predictor, one-sided p-value against the frequency
baseline, post-switch log-loss for players that change tactics, and the counter
policy's wrong-counter rate against its guaranteed bound.

    python scripts/forecast_backtest.py --decisions 2000 --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import json

from kristina_brain.forecast_eval import PLAYERS, simulate, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--decisions", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    args = parser.parse_args()
    report = {
        f"seed_{seed}": {name: summarize(simulate(p, decisions=args.decisions, seed=seed)) for name, p in PLAYERS.items()}
        for seed in args.seeds
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
