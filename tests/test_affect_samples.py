"""Exercise the local observer import without shipping journals."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from kristina_brain.emotions import FAST_STATE_KEYS


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import affect_samples
    return affect_samples


def pair(day=1, intensity=0.8):
    def stamp(time):
        return f"2026-01-{day:02}T{time}+00:00"

    event = dict(incoming_at=stamp("12:04:00"), core_match="pending", seq=1)
    pre = dict(at=stamp("12:04:01"), phase="input", frame=2, state_at=stamp("12:00:00"),
               state=dict.fromkeys(FAST_STATE_KEYS, 0.3), event=event)
    post = dict(at=stamp("12:06:02"), phase="reaction", frame=3, state_at=stamp("12:06:00"),
                state=dict(pre["state"], anxiety=0.4), event=dict(
                    event, core_match="exact", core_at=stamp("12:05:59"), recent_at=stamp("12:06:00"),
                    recent_match="time_only", mode_verified=True, reaction="concern",
                    mode_pattern="concern", recent_intensity=intensity))
    return [pre, post]


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_one_transition_per_instant_across_overlapping_exports(reader, tmp_path):
    early = pair()
    later = pair(2, 0.7)
    save(tmp_path / "live-A.jsonl", [*later, {"phase": "reply"}, {"phase": "finish"}])
    duplicate = deepcopy(early)
    for row in duplicate:
        row["event"]["incoming_at"] = "2026-01-01T17:34:00+05:30"
    save(tmp_path / "letter-watch-B.jsonl", [{"phase": "history"}, *early, *duplicate])
    save(tmp_path / "live-C.jsonl", early)
    first, second = reader.samples(tmp_path)
    assert first.time_only and first.reaction == "concern" and first.hours == pytest.approx(0.1)
    assert (first.before["anxiety"], first.after["anxiety"]) == (0.3, 0.4)
    assert (first.intensity, second.intensity) == (0.8, 0.7)


def test_conflicting_observations_do_not_silently_overwrite(reader, tmp_path):
    save(tmp_path / "live-A.jsonl", pair())
    save(tmp_path / "letter-watch-B.jsonl", pair(intensity=0.6))
    with pytest.raises(reader.SampleConflict):
        reader.samples(tmp_path)
    rows = pair()
    rows[1]["event"]["mode_pattern"] = "neutral"
    save(tmp_path / "letter-watch-B.jsonl", rows)
    with pytest.raises(reader.SampleConflict):
        reader.samples(tmp_path)


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(),
    lambda rows: rows.insert(1, {"phase": "update"}),
    lambda rows: rows[1].update(frame=4),
    lambda rows: rows[0].update(version=2),
    lambda rows: rows[1]["event"].update(core_match="pending"),
    lambda rows: rows[1]["event"].update(recent_match="missing"),
    lambda rows: rows[1]["event"].update(mode_verified=False),
    lambda rows: rows[1]["event"].update(recent_at=rows[0]["state_at"]),
    lambda rows: rows[1]["event"].update(core_at=rows[0]["state_at"]),
    lambda rows: rows[1]["event"].update(recent_intensity=True),
    lambda rows: rows[0]["state"].update(anxiety=float("nan")),
    lambda rows: rows[0]["state"].pop("curiosity"),
])
def test_unbound_or_invalid_measurements_are_rejected(reader, tmp_path, change):
    rows = pair()
    change(rows)
    save(tmp_path / "live-A.jsonl", rows)
    with pytest.raises(reader.MalformedSample):
        reader.samples(tmp_path)
