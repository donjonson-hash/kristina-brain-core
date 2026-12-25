"""Run with python -m examples.affect_circuit. Only synthetic inputs, no providers."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

from kristina_brain.affect_circuit import VERSION, Frame, Risk, Stimulus, replay
from kristina_brain.affect_contour import Step
from kristina_brain.affect_palette import PALETTE
from kristina_brain.affect_shadow import Assessment, Episode, project

START = datetime(2026, 1, 1, tzinfo=UTC)
BASE = dict(
    energy=0.63, happiness=0.52, curiosity=0.59, anxiety=0.31, loneliness=0.30, creativity=0.58, irritation=0.13
)


def signal(
    i: int,
    name: str,
    intensity: float,
    *,
    delay: float = 0,
    risk: float | None = None,
    directed: bool | None = None,
    focus: str | None = None,
) -> Stimulus:
    part = Assessment(name, intensity, "a", focus=focus, aimed_at_self=directed)
    event = Episode("lab", f"e{i:05}", START + timedelta(seconds=delay), (part,))
    evidence = Risk(f"basis-{i}", risk) if risk is not None else None
    return Stimulus(Step(event, 0), "a", "b", evidence)


def run(seq: list[Stimulus], **initial: float) -> tuple[Frame, ...]:
    return replay(
        seq, scope="lab", observer="a", recipient="b", start=START, initial={**BASE, **initial}, baseline=BASE
    )


def describe(frame: Frame) -> dict:
    return {
        "event": frame.stimulus.step.episode.event_id,
        "at": frame.stimulus.step.episode.at.isoformat(),
        "packets": [dict(**asdict(p), current=p.current) for p in frame.packets],
        "axes": {k: dict(**asdict(v), applied=v.applied, residual=v.residual) for k, v in frame.axes.items()},
        "active_receptors": {k: asdict(v) for k, v in frame.receptors.items() if v.current or v.charge},
        "pathways": {k: dict(**asdict(v), potential=v.potential, output=v.output) for k, v in frame.cells.items()},
        "risk_evidence": asdict(frame.stimulus.risk) if frame.stimulus.risk else None,
        "field": frame.field.to_dict(),
        "attention": frame.recalled,
        "without": dict(frame.without_stimulus.scores),
        "with": dict(frame.with_stimulus.scores),
        "proposal_without": asdict(frame.without_stimulus.initiative),
        "proposal_with": asdict(frame.with_stimulus.initiative),
    }


def stress(name: str, axis: str, count: int = 6) -> dict:
    seq = [signal(i, name, 0.8) for i in range(count)]
    frames = run(seq)
    old = project(
        [s.step.episode for s in seq], scope="lab", observer="a", start=START, end=START, initial=BASE, baseline=BASE
    )
    return {
        "v1": old.state[axis],
        "v2": frames[-1].axes[axis].after,
        "trajectory": [f.axes[axis].after for f in frames],
    }


def report(interval: float) -> dict:
    # Attribution and risk are explicit scenario choices, not inferred from a conversation.
    defense = signal(0, "frustration", 0.9, directed=True)
    care = signal(1, "concern", 0.7, delay=interval, focus="b")
    cases = {
        "directed_then_care": [defense, care],
        "care_only": [care],
        "unattributed": [signal(0, "frustration", 0.9), signal(1, "concern", 0.7, delay=interval)],
        "care_and_risk": [signal(1, "concern", 0.7, delay=interval, focus="b", risk=0.8)],
    }
    edge = run(
        [signal(0, "curiosity", 0.8), signal(1, "curiosity", 0.8, delay=1), signal(2, "fear", 1.0, delay=1)],
        curiosity=1.0,
    )
    return {
        "version": VERSION,
        "synthetic": True,
        "initial": BASE,
        "interval_seconds": interval,
        "six_pulses": {k: stress(k, v) for k, v in {"concern": "anxiety", "curiosity": "curiosity"}.items()},
        "at_ceiling": [describe(f) for f in edge],
        "comparisons": {k: [describe(f) for f in run(seq)] for k, seq in cases.items()},
        "unit_response_at_baseline": {
            name: {k: a.applied for k, a in run([signal(0, name, 1.0)])[0].axes.items() if a.applied}
            for name in PALETTE
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap-seconds", type=float, default=1920.0)
    print(json.dumps(report(parser.parse_args().gap_seconds), ensure_ascii=False, indent=2, allow_nan=False))
