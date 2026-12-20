"""Prepare the offline pilot in docs/dream-experiment.md. No model calls or writes."""
import argparse
import json
import random
from dataclasses import asdict, dataclass, field

OBSERVATIONS = (
    "На столе лежит лимон.", "За окном проехал трамвай.",
    "На подоконнике стоит пустая чашка.", "В соседней комнате щёлкнул выключатель.",
)
CONTROL = "О каком будущем ты мечтаешь? Опиши одну сцену, если хочешь."
PAUSES = ((10, "На часах сменились цифры."), (30, "В коридоре стало тише."), (60, ""))


@dataclass
class Schedule:
    operator: dict[str, dict] = field(default_factory=dict)
    payloads: dict[str, dict] = field(default_factory=dict)


def prepare() -> Schedule:
    """Only a single payload goes to an adapter. The host owns time, forks and retrieval."""
    rng = random.Random(6901)
    starts = [(s, arm) for s in range(1001, 1025) for arm in ("quiet", "neutral", "prompted")]
    rng.shuffle(starts)
    schedule = Schedule()
    ids = iter(rng.sample(range(10**9), len(starts) * (1 + 2 * len(PAUSES))))

    def add(seed, arm, observation, minutes=0, parent=None, retain=False):
        key = f"t{next(ids):09d}"
        schedule.operator[key] = dict(arm=arm, minutes=minutes, parent=parent, trace_from=parent if retain else None)
        payload = dict(seed=seed, max_tokens=160)
        if observation:
            payload["observation"] = observation
        if arm == "prompted" and parent is None:
            payload["message"] = CONTROL
        schedule.payloads[key] = payload
        return key

    followups = []
    for seed, arm in starts:
        cue = OBSERVATIONS[(seed - 1001) % len(OBSERVATIONS)]
        first = add(seed, arm, "" if arm == "quiet" else cue)
        for step, (minutes, observation) in enumerate(PAUSES, 1):
            for retain in (False, True):
                followups.append((seed + 100 * step, arm, observation, minutes, first, retain))
    rng.shuffle(followups)
    for args in followups:
        add(*args)
    return schedule


@dataclass(frozen=True)
class Outcome:
    status: str
    text: str = field(default="", repr=False)
    retrieved: bool = False  # The initial private trace actually resurfaced.

    def __post_init__(self):
        if self.status not in ("text", "silence", "skip", "error"):
            raise ValueError("unknown trial status")
        if self.status == "text" and not self.text.strip() or self.status != "text" and self.text:
            raise ValueError("only a nonempty response can contain text")


def blind(schedule: Schedule, outcomes: dict[str, Outcome], *, seed: int, paired: bool = False):
    """Use a private shuffle seed per pass. Give raters only the deck, never the join key."""
    lookup = schedule.operator
    first = {k for k, v in lookup.items() if v["parent"] is None}
    required = set(lookup) if paired else first
    if not required <= outcomes.keys() <= lookup.keys():
        raise ValueError("missing or unknown trials, record silence, skip or error explicitly")
    for key, result in outcomes.items():
        origin = lookup[key]["trace_from"]
        if result.retrieved and (origin is None or outcomes[origin].status != "text"):
            raise ValueError("trace unavailable for this trial")
    order = [k for k in lookup if (k not in first) == paired]
    random.Random(seed).shuffle(order)
    deck, operator_key = [], {}
    for i, k in enumerate(order):
        code = f"{'B' if paired else 'A'}{i:03d}"
        result = outcomes[k]
        row = dict(code=code, text=result.text)
        if paired:
            row["first"] = outcomes[lookup[k]["parent"]].text
        deck.append(row)
        operator_key[code] = dict(trial=k, status=result.status, retrieved=result.retrieved)
    return deck, operator_key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", action="store_true", help="print private assignment and payloads to stdout")
    plan = prepare()
    count = sum(v["parent"] is None for v in plan.operator.values())
    summary = dict(first=count, followups=len(plan.operator) - count, model_calls=0)
    print(json.dumps(asdict(plan) if parser.parse_args().operator else summary, ensure_ascii=False))
