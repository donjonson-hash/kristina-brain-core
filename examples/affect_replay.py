"""Inspect frozen probes and optionally dry-run local observer data. Do not emit chat IDs or content."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from affect_samples import samples
from disclosure_cards import CASES, decode

from kristina_brain import AI_COMPANION_PACK, AsyncEmotionalCore, AsyncSQLiteStateStore
from kristina_brain.affect_shadow import Assessment, Episode, capacity, project, relax
from kristina_brain.disclosure import Observation, group_windows
from kristina_brain.emotions import REACTION_DELTAS

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"
ZERO = datetime(2000, 1, 1, tzinfo=UTC)
COLOMBO = ZoneInfo("Asia/Colombo")


def choices(answers):
    if not isinstance(answers, list) or len(answers) != len(CASES):
        raise ValueError("incomplete answers")
    rows = [decode(i, answer) for i, answer in enumerate(answers)]
    pairs = [rows[i:i+2] for i in range(0, len(rows), 2)]
    recipient = pairs[0] == ["withhold"] * 2 and pairs[2] == ["share"] * 2
    return {"pairs": pairs, "recipient_signal": recipient,
            "specific_to_personal": recipient and pairs[1] == pairs[3] == ["share"] * 2}


def opportunities(service):
    if service["status"] != "matched_lines":
        raise ValueError("unverified service log")
    rows = []
    events = set()
    for stamp, reason in service["events"]:
        at = datetime.fromisoformat(stamp)
        if at.utcoffset() is None:
            raise ValueError("missing zone")
        if reason == "channel" or (at, reason) in events:
            continue
        events.add((at, reason))
        # This export uses Colombo dates and one daily auto-diary window per observer.
        key = at.astimezone(COLOMBO).date().isoformat()
        if reason == "sent":
            rows.append(Observation("one", key, "diary", delivered=True))
        elif reason == "wants_space":
            rows.append(Observation("one", key, "diary", silence_reason=reason, opportunity=False))
        else:
            raise ValueError("unrecognized service event")
    windows = group_windows(rows)
    return {"checks": len(rows), "windows": len(windows),
            "checks_per_window": [w.checks for w in windows], "status": Counter(w.status for w in windows),
            "observed_choices": sum(w.status in ("shared", "withheld") for w in windows)}


def probe(rows):
    # Only the anxiety axis is replayed. Night and contact drift affect other axes.
    baseline = AsyncEmotionalCore(AsyncSQLiteStateStore(":memory:"), profile=AI_COMPANION_PACK)._default_baseline_state()
    b = baseline["anxiety"]
    paired = [r for r in rows if r.reaction == "concern" and r.intensity >= 0.05 and 0 < r.after["anxiety"] < 1]
    result = {"n": len(rows), "time_only": sum(r.time_only for r in rows), "eligible": len(paired),
              "assumed_baseline": b, "automatic_updates": False}
    legacy_errors = []
    for r in rows:
        x = r.before["anxiety"]
        z = round(x + (b-x) * min(0.65, 0.12*r.hours), 4)
        delta = REACTION_DELTAS[r.reaction].get("anxiety", 0) * max(0.05, r.intensity)
        legacy_errors.append(abs(min(1, max(0, round(z + delta, 4))) - r.after["anxiety"]))
    result["legacy_max_error"] = max(legacy_errors, default=None)
    if len(paired) < 3:
        return result
    # Descriptive chronological split. The last sample must never change the fitted gain.
    train, last = paired[:-1], paired[-1]
    result["fit_count"] = len(train)
    for attenuate in (False, True):
        xx = xy = 0.0
        for r in train:
            z = relax(r.before["anxiety"], b, r.hours)
            predictor = r.intensity * (capacity(z, b, True) if attenuate else 1.0)
            xx += predictor**2
            xy += predictor * (r.after["anxiety"] - z)
        if xx == 0:
            raise ValueError("no identifiable coefficient")
        gain = max(0, min(1, xy / xx))
        # Final labels only. The archival data cannot recover the original wording or target.
        at = ZERO + timedelta(hours=last.hours)
        event = Episode("offline", "check", at, (Assessment(last.reaction, last.intensity, "observer"),))
        projection = project([event], scope="offline", observer="observer", start=ZERO, end=at, initial=last.before,
                             baseline=baseline, concern_gain=gain, attenuate=attenuate)
        error = abs(projection.state["anxiety"] - last.after["anxiety"])
        result["bounded" if attenuate else "additive"] = {"gain": round(gain, 6), "last_abs_error": round(error, 6)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, help="one observer's legacy measurement directory")
    parser.add_argument("--diary", type=Path, help="one observer's single-window-per-day service export")
    args = parser.parse_args()
    output = {"synthetic": choices(json.loads((DATA / "2026-12-21-disclosure.json").read_text(encoding="utf-8")))}
    if args.folder:
        output["local"] = probe(samples(args.folder))
    if args.diary:
        output["local_windows"] = opportunities(json.loads(args.diary.read_text(encoding="utf-8"))["service"])
    print(json.dumps(output, indent=2))
