"""Run with python -m examples.roboparty_affect from an editable checkout. Synthetic only."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import kristina_brain

from kristina_brain import AI_COMPANION_PACK, Appraisal
from kristina_brain.affect_contour import Frame, Step, replay
from kristina_brain.affect_shadow import Assessment, Episode

START = datetime(2000, 1, 1, 10, tzinfo=UTC)
BASE = dict(energy=0.655, happiness=0.5464, curiosity=0.6692, anxiety=0.275,
            loneliness=0.325, creativity=0.665, irritation=0.1072)


def scenarios() -> dict[str, Frame]:
    _, evidence = Appraisal.parse_with_evidence('{"reaction":"interest","intensity":0.8}', "")
    curious = Assessment(evidence.raw, evidence.intensity, "observer", cause="object", focus="object")
    explore = Step(Episode("demo", "explore", START, (curious,)), 0.0)
    mixed = Step(Episode("demo", "mixed", START, (
        Assessment("concern", 0.9, "observer", cause="news", focus="visitor"),
        Assessment("warmth", 0.6, "observer", cause="visitor", focus="visitor"),
    )), 0.0)
    pause = Step(Episode("demo", "later", START + timedelta(hours=6), ()), 6.0)

    def run(initial: dict[str, float], *steps: Step) -> tuple[Frame, ...]:
        return replay(steps, scope="demo", observer="observer", recipient="visitor",
                      start=START, initial=initial, baseline=BASE, profile=AI_COMPANION_PACK)

    ready = dict(BASE, energy=0.82, curiosity=0.84, irritation=0.06)
    tense = dict(ready, anxiety=0.84, irritation=0.72)
    open_frame, = run(ready, explore, explore)
    held, later = run(tense, explore, pause)
    both, = run(BASE, mixed)
    return {"curiosity": open_frame, "overload": held, "mixed": both, "pause": later}


def report(frame: Frame) -> dict[str, object]:
    probe = frame.with_stimulus
    return {
        "before": dict(frame.before), "after": dict(frame.after),
        "before_ask": frame.without_stimulus.desires["ask"],
        "ask": probe.desires["ask"], "alone": probe.desires["be_alone"],
        "reason": probe.initiative.reason, "intent": probe.initiative.intention,
        "weights": [trace.weight for trace in frame.traces],
        "observed_topic_choices": sum(w.status in ("shared", "withheld") for w in frame.topics),
    }


def demo_inputs(frame: Frame):
    # Demo-specific rule for unsolicited gestures. The Core does not infer consent from a desire.
    allowed = frame.with_stimulus.initiative.reason != "wants_space"
    return frame.expression_inputs(allow_expression=allowed, speaking=False)


def lab_probe(directory: Path, frames: dict[str, Frame]) -> dict[str, dict[str, object]]:
    """Load only the three adapters from a trusted local embodiment-lab checkout."""
    directory = directory.resolve(strict=True)
    kristina_brain.__path__.insert(0, str(directory))
    try:
        from kristina_brain import affect_expression, embodiment, ros2_mock
    finally:
        kristina_brain.__path__.pop(0)
    for module in (affect_expression, embodiment, ros2_mock):
        if Path(module.__file__).resolve().parent != directory:
            raise RuntimeError("lab adapter version mismatch")

    records = {}
    with TemporaryDirectory() as tmp:
        mock = ros2_mock.MockAdapter(Path(tmp) / "ledger.db")
        for name, frame in frames.items():
            record = report(frame)
            args = demo_inputs(frame)
            goal = "demo." + name
            action = affect_expression.project(**args).action(goal) if args else None
            record.update(cue=None, statuses=[], physical_effect_verified=False)
            if action is not None:
                intent = ros2_mock.to_intent(action)
                events = [mock.submit(action), mock.start(goal), mock.complete(goal), mock.submit(action)]
                statuses = [event.status for event in events]
                if (not isinstance(intent, ros2_mock.Expression) or intent.goal_id != goal
                        or statuses != ["accepted", "started", "simulated_completed", "duplicate"]
                        or any(e.goal_id != goal or e.evidence != "synthetic_only"
                               or e.physical_effect_verified is not False for e in events)):
                    raise RuntimeError("unexpected mock outcome")
                record.update(cue=intent.name, intensity=intent.intensity, statuses=statuses)
            records[name] = record
    if [row["cue"] for row in records.values()] != ["brow_raise", None, None, None]:
        raise RuntimeError("unexpected expression mapping")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, help="trusted embodiment-lab src/kristina_brain directory")
    args = parser.parse_args()
    frames = scenarios()
    output = lab_probe(args.lab, frames) if args.lab else {k: report(f) for k, f in frames.items()}
    print(json.dumps(output, indent=2, allow_nan=False))
