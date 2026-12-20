"""Offline reproduction of supported links, misses and withheld answers."""
import asyncio
import json
from collections import Counter
from pathlib import Path

from authoring import replay


async def main() -> None:
    path = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-19-reading-change.json"
    totals = Counter()
    cases = json.loads(path.read_text(encoding="utf-8"))
    for case in cases:
        # Keep annotations outside of the memory engine.
        lines = case["events"]
        result = await replay(lines, case["query"], infer_reading_change=True)
        refs = (result.first_index, result.previous_index, result.experience_index, result.meaning_index)
        quotes = (result.quotation, result.previous_quote, result.experience_quote, result.meaning_quote)
        if result.status == "candidate":
            if None in refs or tuple(lines[i] for i in refs) != quotes:
                raise AssertionError((case["id"], "unresolvable evidence"))
            outcome = "hit" if [i + 1 for i in refs] == case["expected"] else "wrong"
        else:
            if any(v is not None for v in (*refs, *quotes)):
                raise AssertionError((case["id"], "leaked evidence"))
            outcome = "miss" if case["expected"] else "pass" if result.status == "pass" else "abstain"
        if outcome != case["final"] or result.status != case["status"]:
            raise AssertionError((case["id"], outcome, result.status))
        totals[outcome] += 1
    print(dict(totals))


if __name__ == "__main__":
    asyncio.run(main())
