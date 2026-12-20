"""Hold every pair of roles fixed while swapping which complete scenes are known."""
from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
from shutil import copyfile


async def controls(root: Path) -> dict:
    from novel_imagery import prepare, sample

    # Both halves contain each binary pair exactly once in every projection.
    full = tuple(product((0, 1), repeat=3))
    corpora = {
        "even": tuple(key for key in full if sum(key) % 2 == 0),
        "odd": tuple(key for key in full if sum(key) % 2 == 1),
        "full": full,
    }
    root.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    records = []
    original = {}
    order_matches = 0
    for target, reverse in product((0, 1), (False, True)):
        prefix = f"parity-{target}-{int(reverse)}"
        bases = {}
        for arm, old in corpora.items():
            base = root / f"{prefix}-{arm}.db"
            await prepare(base, target=target, old=old, reverse=reverse, size=2)
            bases[arm] = base

        for seed in range(1001, 1005):
            keys = {}
            for arm, old in corpora.items():
                copy = root / f"{prefix}-{arm}-{seed}.db"
                copyfile(bases[arm], copy)
                result = await sample(copy, seed)
                key = result["key"]
                unseen = {k for k in full if k[1] == target and k not in old}
                valid = (result["status"] == "created" and key in unseen if unseen
                         else result["status"] == "known" and key is None)
                if (not valid or result["new_pairs"] or result["available"] != len(unseen)
                        or result["recalled"] != 4 - len(unseen)):
                    raise AssertionError((target, reverse, seed, arm, result))
                keys[arm] = key
                counts[result["status"]] += 1
                if arm != "full":
                    if reverse:
                        order_matches += int(original[target, seed, arm] == key)
                    else:
                        original[target, seed, arm] = key
            if keys["even"] == keys["odd"]:
                raise AssertionError("swapping the known triples left the selected scene unchanged")
            records.append([target, reverse, seed, keys["even"], keys["odd"], keys["full"]])

    return {
        "roles": ["activity", "place", "detail"],
        "corpora": corpora,
        "samples": sum(counts.values()),
        "created_without_new_pairs": counts["created"],
        "known_without_output": counts["known"],
        "changed_after_swap": len(records),
        "order_reversal": {"matched": order_matches, "total": len(original)},
        "columns": ["target", "reverse", "seed", "even", "odd", "full"],
        "records": records,
    }
