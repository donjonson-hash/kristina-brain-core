"""Private synthetic replay. Run with python -m examples.ambivalence."""

import json
from datetime import UTC, datetime, timedelta

from kristina_brain.affect_circuit import Risk, Stimulus, replay
from kristina_brain.affect_contour import Step
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.ambivalence import VERSION, Pair, Report, Topic
from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice

START = datetime(2026, 1, 1, 8, tzinfo=UTC)
TOPIC = Topic("story", "a", "b", "meeting")
UNKNOWN = Pair()
BASE = dict(energy=0.63, happiness=0.52, curiosity=0.59, anxiety=0.31, loneliness=0.3, creativity=0.58, irritation=0.13)


def event(name, hours, *, warmth=None, wariness=None, contact=UNKNOWN, disclosure=UNKNOWN, choice=None, risk=None):
    parts = tuple(
        Assessment(label, value, "a", focus="b")
        for label, value in (("warmth", warmth), ("wariness", wariness))
        if value is not None
    )
    episode = Episode("story", name, START + timedelta(hours=hours), parts)
    report = Report(TOPIC, episode, contact, disclosure)
    return Stimulus(Step(episode, hours, choice=choice), "a", "b", risk, report)


def observed_choice(name, contact):
    private = Observation("story", name, "private", opportunity=True, choice="withhold")
    public = Observation("story", name, "public", opportunity=True, choice="share" if contact else "withhold")
    return Choice("story", name, "b", contact, None, None, private, public)


def timeline():
    # Choices are separate observations. Nothing in these inputs is sent or read from a live chat.
    return [
        event("first", 0, warmth=0.9, wariness=0.9, contact=Pair(0.85, 0.65), disclosure=Pair(0.7, 0.95)),
        event("contact", 1, choice=observed_choice("contact", True)),
        event("no_contact", 2, choice=observed_choice("no_contact", False)),
        event("quiet", 24 * 30),
        event("partial", 24 * 30 + 1, warmth=0.75),
        event("again", 24 * 30 + 2, warmth=0.8, wariness=0.6, contact=Pair(0.9, 0.2), risk=Risk("test", 0.8)),
        event("update", 24 * 30 + 3, warmth=0.8, wariness=0.0),
    ]


def run(items):
    return replay(items, scope="story", observer="a", recipient="b", start=START, initial=BASE, baseline=BASE)


def channel_record(channel):
    previous = channel.last_complete
    return {
        "status": channel.status,
        "now": [channel.current.first, channel.current.second],
        "overlap": channel.current.overlap,
        "last_complete_event": previous.event_id if previous else None,
        "last_complete_overlap": previous.levels.overlap if previous else None,
        "opened_at": previous.opened_at.isoformat() if previous and previous.opened_at else None,
    }


def demo():
    rows = []
    for frame in run(timeline()):
        record = frame.ambivalence
        choice = frame.stimulus.step.choice
        axis = frame.axes["anxiety"]
        rows.append(
            {
                "event": record.event_id,
                "at": record.at.isoformat(),
                "feelings": channel_record(record.warmth_wariness),
                "contact_distance": channel_record(record.contact_distance),
                "share_privacy": channel_record(record.share_privacy),
                "anxiety": {"excitation": axis.positive, "inhibition": axis.negative, "delta": axis.applied},
                "observed_contact": choice.contact if choice else None,
                "observed_private_choice": choice.private.choice if choice else None,
                "initiative_probe": frame.with_stimulus.initiative.reason,
            }
        )
    return {"version": VERSION, "synthetic": True, "private": True, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
