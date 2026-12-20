"""Replay the 40 synthetic title cases. Indices in this fixture start at 1."""
import asyncio
import json
from pathlib import Path

from authoring import replay


async def main() -> None:
    path = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-18-title-cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    for case in cases:
        result = await replay(case["events"], case["query"])
        links = [i + 1 if i is not None else None for i in result.bases]
        if links != case["links"] or result.status != case["decision"]:
            raise AssertionError((case["id"], result.status, links))
        if case["expected"]:
            first, latest = (n - 1 for n in case["expected"])
            if (
                (result.first_index, result.meaning_index) != (first, latest)
                or result.quotation != case["events"][first] or result.meaning_quote != case["events"][latest]
            ):
                raise AssertionError(case["id"])
        elif result.quotation or result.status not in ("unavailable", "ambiguous"):
            raise AssertionError(case["id"])
    print(f"{len(cases)} cases matched, including intermediate links.")


if __name__ == "__main__":
    asyncio.run(main())
