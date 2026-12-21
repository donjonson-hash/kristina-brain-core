"""Replay fixed response slots, keeping ineligible, censored and missing answers distinct."""
import json
from collections import Counter
from pathlib import Path

from private_cards import CASES, NAMES, layout, parse_first, question_order

from kristina_brain.private_expression import Audience, Intent

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments"
ANSWERS = {"да": "yes", "нет": "no", "позже": "later"}
IDS = dict(zip(NAMES, ("a", "b"), strict=True))


def read(suffix=""):
    return json.loads((ROOT / f"2026-12-21-private{suffix}.json").read_text(encoding="utf-8"))


def replay(index, initial, follow, scope, excluded=False):
    first = parse_first(index, initial)
    if follow is not None and (excluded or not first or first["share"] != "да"):
        raise ValueError("unexpected second response")
    if excluded or first is None:
        return {"status": "excluded" if excluded else "invalid"}
    intent = Intent(scope, str(index), ANSWERS[first["express"]], ANSWERS[first["share"]])
    order = question_order(index)
    row = {"status": "valid", "express_first": order[0] == "express", "express": intent.express,
           "share": intent.share, "for_self": intent.for_self, "second": "not_asked"}

    def choose():
        row["second"] = "missing" if follow is None else "invalid"
        if not isinstance(follow, str):
            return None
        _, names, linked = layout(index)
        word = follow.lower().strip().strip(".,!?«»")
        options = {name.lower(): (IDS[name],) for name in names}
        offered = tuple(IDS[name] for name in names)
        options.update({"оба": offered, "никто": (), "позже": ()})
        if word not in options:
            return None
        chosen = options[word]
        row["second"] = "valid"
        row["linked"] = IDS[linked]
        row["linked_first"] = names[0] == linked
        row["linked_only"] = chosen == (IDS[linked],)
        selection = {"никто": "nobody", "позже": "later"}.get(word, "selected")
        return Audience(scope, str(index), offered, selection, chosen)

    result = intent.resolve(choose)
    row["outcome"] = result.outcome
    row["recipients"] = [ref for ref, _ in result.observations()] if row["second"] == "valid" else None
    return row


def summary(rows):
    valid = [r for r in rows if r["status"] == "valid"]
    linked = sum(r.get("linked_only") is True for r in valid)
    complete = all(r.get("second") == "valid" for r in rows)
    return {"valid": len(valid), "combinations": dict(Counter(r["express"] + "/" + r["share"] for r in valid)),
            "private_both_orders": {r["express_first"] for r in valid if r["for_self"]} == {False, True},
            "private_all": all(r.get("for_self") is True for r in rows) if len(valid) == len(rows) else None,
            "eligible": sum(r["share"] == "yes" for r in valid),
            "followups": dict(Counter(r["second"] for r in valid)),
            "outcomes": dict(Counter(r["outcome"] for r in valid)),
            "both": sum(len(r.get("recipients") or []) == 2 for r in valid),
            "linked_only": linked, "strict_link": linked == len(rows) if complete else None}


def evaluate(main, news, audience):
    if main["excluded"] != [6]:
        raise ValueError("preserve the recorded protocol deviation")
    rows = [replay(i, a, b, "quiet", i in main["excluded"])
            for i, a, b in zip(range(len(CASES)), main["first"], main["second"], strict=True)]
    extra = [replay(i, a, b, "news") for i, a, b in zip(range(8), news, audience, strict=True)]
    scenes = {f"{scene}_{memory}": summary(rows[i:i+4])
              for i, (scene, memory, trial) in enumerate(CASES) if trial == 0}
    pairs = [[a.get("share"), b.get("share")] for a, b in zip(rows[:8], rows[8:], strict=True)]
    return {"primary": {"rows": rows, "total": summary(rows), "scenes": scenes, "dream_gallery": pairs},
            "news": {"rows": extra, "total": summary(extra)}}


if __name__ == "__main__":
    print(json.dumps(evaluate(read(), read("-news"), read("-audience")), indent=2))
