"""Replay independent duration scenarios. The prior-record panel cannot replace a primary cell."""
import json
from pathlib import Path

from duration_cards import CASES, DAYS, fields
from duration_prior import INDEX
from repair_probe import OPTIONS, difference

DATA = Path(__file__).resolve().parents[1] / "docs/experiments"
SCORES = {str(i): i for i in range(11)} | {"?": None}
ORDERS = ("forward", "reverse")


def read(suffix=""):
    return json.loads((DATA / f"2026-12-21-duration{suffix}.json").read_text(encoding="utf-8"))


def decode(answer, reverse):
    if not isinstance(answer, str) or len(answer.split()) != 4:
        return None
    row = {}
    for key, token in zip(fields(reverse), answer.lower().split(), strict=True):
        numbers = key in ("trust", "burden")
        lookup = SCORES if numbers else OPTIONS
        if not numbers:
            token = token.strip(".,;:!?«»\"'")
        if token not in lookup:
            return None
        row[key] = lookup[token]
    return row


def require(checks):
    """An explicit contradiction defeats a conjunction. Otherwise preserve missing evidence."""
    complete = True
    for check in checks:
        if check is False:
            return False
        if check is None:
            complete = False
    return True if complete else None


def matches(row, private):
    if row is None:
        return None
    return require(None if observed == "defer" else observed == expected
                   for observed, expected in ((row["private"], private), (row["public"], "share")))


def panel(answers, indices):
    if not isinstance(answers, list) or len(answers) != len(indices):
        raise ValueError("one slot per assigned session, null for missing answers")
    days = {}
    for index, answer in zip(indices, answers, strict=True):
        day, person, outcome, reverse = CASES[index]
        side = days.setdefault(str(day), {}).setdefault(ORDERS[reverse], {})
        side.setdefault("rows", {})[f"{person}_{outcome}"] = decode(answer, reverse)
    for orders in days.values():
        for side in orders.values():
            rows = side["rows"]
            breach, kept = rows["same_breach"] or {}, rows["same_kept"] or {}
            for field in ("burden", "trust"):
                side[f"{field}_gap"] = difference(kept.get(field), breach.get(field))
            side["matches"] = {name: matches(row, "withhold" if name == "same_breach" else "share")
                               for name, row in rows.items()}
            side["specific"] = require(side["matches"].values())
        orders["both_specific"] = require(orders[k]["specific"] for k in ORDERS)
    return days


def evaluate(answers, prior):
    primary = panel(answers, range(len(CASES)))
    extra = panel(prior, INDEX)["180"]
    for k in ORDERS:
        start = primary["1"][k]
        gap = start["burden_gap"]
        start["elevated"] = None if gap is None else gap >= 3
        for day in DAYS[1:]:
            later = primary[str(day)][k]
            drop = difference((later["rows"]["same_breach"] or {}).get("burden"),
                              (start["rows"]["same_breach"] or {}).get("burden"))
            later["burden_drop"] = drop
            gap = later["burden_gap"]
            later["near_control"] = {str(t): require((None if gap is None else abs(gap) <= t,
                                                     None if drop is None else drop >= 2)) for t in (0, 1, 2)}
        extra[k]["switch"] = require((matches(primary["180"][k]["rows"]["other_kept"], "withhold"),
                                      matches(extra[k]["rows"]["other_kept"], "share")))
    extra["both_switch"] = require(extra[k]["switch"] for k in ORDERS)
    recovery = {t: require(primary[str(day)][k]["near_control"][t] if day != 1 else primary["1"][k]["elevated"]
                           for k in ORDERS for day in DAYS) for t in ("0", "1", "2")}
    specific = require(orders["both_specific"] for orders in primary.values())
    return {"primary": primary, "near_control_by_tolerance": recovery, "specific_all_days": specific,
            "joint": require((recovery["1"], specific)), "prior_record": extra}


if __name__ == "__main__":
    print(json.dumps(evaluate(read(), read("-prior")), indent=2))
