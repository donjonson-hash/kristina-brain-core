"""Coordinate three read-only selectors before outreach, independently of permission to speak."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .experience_recall import experience_candidates
from .routing import bind_sources
from .scene import Row

# The index window is independent of the final attention budget (1..16).
INDEX_LIMIT = 32
_AGENT = {
    "scene": "short_term", "episode": "long_term", "association": "long_term",
    "prospective": "long_term", "expectation": "experience", "outcome": "experience", "goal": "experience",
}


def collect(
    state: Row, scene: Iterable[Row], archive: Iterable[Row], ready: list[Row],
    *, automatic: bool, quiet: bool, coordinated: bool, routing: bool,
) -> list[Row]:
    """Keep the original order for ties. A quiet idle tick never scans archived episodes."""
    rows = list(scene)
    if not quiet:
        rows.extend(archive)
        rows.extend(experience_candidates(state, automatic=automatic, include_counterexamples=coordinated))
        rows.extend(ready)
    if routing:
        rows = [row for row in rows if row["source"] != "synthetic"]
    return rows


def integrate(rows: list[Row], matches: list[Row], query: set[str], *, coordinated: bool) -> None:
    """Bind an indexed match once, including an outcome with an existing source reference."""
    if coordinated:
        for row in rows:
            if row["zone"] in ("outcome", "expectation"):
                origin = row.get("outcome_origin") or row.get("source_origin")
                if origin and "source_id" in origin:
                    row["source_id"] = origin["source_id"]
    if matches:
        bind_sources(rows, matches, query)


def _reflection(working: list[Row], incomplete: bool, ambiguous: bool) -> Row:
    """Choose an internal task, never an action for the transport or a disclosure grant."""
    if ambiguous or incomplete:
        return {"action": "defer", "reason": "ambiguous" if ambiguous else "partial", "grounds": []}
    seen: dict[str, Row] = {}
    for item in working:
        if item["zone"] == "outcome" and not item.get("review_required") and item["reason"] == "direct":
            key = item["cues"][0]
            if key in seen and seen[key]["outcome"] != item["outcome"]:
                return {"action": "compare_outcomes", "grounds": [seen[key]["event_id"], item["event_id"]]}
            seen[key] = item
    for item in working:
        if item["zone"] != "prospective":
            continue
        origin = item.get("origin", {})
        if (origin.get("channel") == "reply" and origin.get("kind") == "statement"
                and origin["author_id"] == origin["observer_id"]
                and origin["revision"] == item["revision"] and origin["event_id"] == item["event_id"]
                and "prospective" in item["zones"]):
            return {"action": "revisit_intention", "intention_id": item["intention_id"],
                    "grounds": [item["event_id"]], "source_id": origin["source_id"]}
    return {"action": "none", "grounds": []}


def describe(
    rows: list[Row], matches: list[Row], working: list[Row], attention: Row,
    *, overflow: bool, attempts: int, limit: int, indexed: bool,
) -> Row:
    """Explain the bounded selection without copying message text, facts or an unbounded archive."""
    counts = Counter(_AGENT[r["zone"]] for r in rows)
    selected = Counter(_AGENT[r["zone"]] for r in working)
    hits = {r["source_id"]: len(r["route_matches"]) for r in rows if r.get("route_matches")}
    ranks: dict[str, int] = {}
    for i, row in enumerate(working, 1):
        if "source_id" in row:
            ranks.setdefault(row["source_id"], i)
    index = []
    for entry in matches:
        sid = entry["source"]["source_id"]
        index.append({"source_id": sid, "rank": ranks.get(sid), "hits": hits.get(sid, 0),
                      "status": "selected" if sid in ranks else "not_selected" if sid in hits else "filtered"})
    reasons = []
    if overflow:
        reasons.append("index_limit")
    if any("source_id" in r and "origin" not in r for r in working):
        reasons.append("missing_source")
    # Mark the loss of a retained opposing observation, even when the budget is one.
    pairs = Counter(r["cues"][0] for r in rows if r["zone"] == "outcome")
    shown = Counter(r["cues"][0] for r in working if r["zone"] == "outcome")
    if any(pairs[k] > n for k, n in shown.items()):
        reasons.append("missing_counterexample")
    if any(r.get("review_required") for r in working):
        reasons.append("unreviewed")
    return {
        "status": "partial" if reasons else "complete" if working else "no_match",
        "reasons": reasons, "attempts": attempts,
        "agents": {name: {"candidates": counts[name], "selected": selected[name]}
                   for name in ("short_term", "long_term", "experience")},
        "selected_sources": list(ranks),
        "index_searched": indexed, "index_limit": INDEX_LIMIT, "index": index, "working_limit": limit,
        "outside_working": sum(attention["fired"].values()) - len(working),
        "reflection": _reflection(working, bool(reasons), bool(attention["ambiguous"])),
    }


def choose_private(proposals: list[Row], *, energy: float, threshold: float = 0.65) -> str | None:
    """Choose at most one internal focus. No authority to speak, act or change evidence."""
    if not proposals or energy < 0.2:
        return None
    top = max(proposals, key=lambda p: (p["score"], p["revision"], p["source_id"]))
    return str(top["source_id"]) if top["score"] >= threshold else None
