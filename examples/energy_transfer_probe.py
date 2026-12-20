"""Replay the locked energy experiment and compare identical sandbox snapshots."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from context_cards import FEATURES, TEST, TRAIN
from context_taste_probe import DATA, decision, describe, read
from visual_transfer_probe import prepare_sites, sample_site, triad

from kristina_brain.context_taste import confirm, summarize
from kristina_brain.scene_preferences import EnergyTransfer

SITES = ("Я у рыбацких сетей на берегу.", "Я у старого маяка.", "Я на палубе парома.")


async def prepare(path, cues):
    details = {source: " ".join(FEATURES[i][b] for i, b in enumerate(bits)) for source, bits in cues.items()}
    await prepare_sites(path, SITES, details)


async def sample(base, cues, seed, energy, panels=None):
    def bind(study):
        return None if panels is None else EnergyTransfer(study, *panels, subject="12", features=cues)

    return await sample_site(base, cues, seed, bind, energy=energy)


async def replay(root):
    locked = json.loads((DATA / "2026-12-20-context-decision.json").read_text(encoding="utf-8"))
    if json.loads(json.dumps(decision())) != locked:
        raise AssertionError("training decision changed")
    train, test = read(TRAIN), read(TEST)
    rule = confirm(summarize(train), summarize(test))
    runs = []
    for polarity in range(2):
        base = root / f"city-{polarity}.db"
        cues = triad(polarity, 0)
        await prepare(base, cues)
        for energy, seed in product((0.20, 0.50, 0.80), range(1001, 1013)):
            off, on = [await sample(base, cues, seed, energy, panels) for panels in (None, (train, test))]
            if off[0] != on[0] or (rule is None and off != on):
                raise AssertionError("unexpected change in background composition")
            runs.append([polarity, energy, seed, off[0], *["".join(map(str, r[1])) for r in (off, on)]])
    return {"training": locked, "verification": describe(test), "confirmed": rule,
            "reversals": [asdict(r) for r in (*train, *test) if r.outcome == "reversed"],
            "changed": sum(r[-1] != r[-2] for r in runs),
            "columns": ["minority", "energy", "seed", "activity", "off", "on"], "runs": runs}


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), separators=(",", ":")))
