"""Compare the same two private images after a silent interval on separate SQLite copies."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import timedelta
from itertools import product
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from novel_imagery import ACTIVITIES, AT, AUTHOR, DETAILS, SCOPE, passive, record, scripted, world

from kristina_brain import Appraisal, MemorySource
from kristina_brain.appraisal import ALLOWED_REACTIONS
from kristina_brain.composition import image_cues
from kristina_brain.interaction import Settings

SEEDS = range(1001, 1017)
ARMS = ("diagonal", "crossed", "all", "none")
SIGHTS = ("Я представляю перила моста между островами.", "Я представляю арки моста между островами.")


DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def load(name):
    return json.loads((DATA / f"2026-12-20-image-{name}.json").read_text(encoding="utf-8"))


def ratings(code, answers):
    order = list(range(18))
    Random(int(code)).shuffle(order)
    result = [""] * 18
    for i, tag in zip(order, answers, strict=True):
        if tag not in ALLOWED_REACTIONS:
            raise ValueError(tag)
        result[i] = tag
    return result


async def prepare(path, arm, reactions=None):
    scenes = load("diary")

    async def observe(brain, day, index, key, line, cues, curious):
        if reactions is None:
            await record(brain, key, line, "observed", cues, curious=curious)
            return
        at = brain.clock.now_utc()
        line = scenes[day][index]
        tag = reactions[day * 6 + index]
        response = await brain.ingest_message(
            scope_id=SCOPE, event_id=key, user_input=line, memory_cues=cues,
            explicit_appraisal=Appraisal(tag, 0.5, line, "keep", "", ""),
        )
        if not response["event_applied"] or response["scheduled_intention_id"]:
            raise AssertionError("unexpected event")
        await brain.record_memory_source(SCOPE, source=MemorySource(
            source_id=key, event_id=key, observer_id=AUTHOR, author_id="host",
            kind="observed", channel="observation", occurred_at=at,
        ))
        brain.clock.advance(minutes=1)

    async with world(path, AT - timedelta(days=3)) as brain:
        for day in range(3):
            brain.clock.set_utc(AT - timedelta(days=3 - day))
            for i, line in enumerate(SIGHTS):
                await record(brain, f"visit.{day}.{i}", line, "observed", [f"topic.p{i}"], curious=i == 0 or day < 2)
            for d in range(2):
                await observe(brain, day, d, f"bridge.{day}.{d}", f"На мосту между островами. {DETAILS[d][0]}",
                             image_cues(place="bridge", detail=f"d{d}"), curious=True)
            for a, d in product(range(2), repeat=2):
                curious = arm == "all" or (arm == "diagonal" and a == d) or (arm == "crossed" and a != d)
                line = ACTIVITIES[a][0].replace("Я ", "Художница ") + " " + DETAILS[d][0]
                await observe(brain, day, 2 + 2 * a + d, f"pair.{day}.{a}.{d}", line,
                             image_cues(activity=f"a{a}", detail=f"d{d}"), curious=curious)
        brain.clock.set_utc(AT - timedelta(minutes=20))
        for i in range(2):
            await record(brain, f"act.{i}", ACTIVITIES[i][0], "statement", image_cues(activity=f"a{i}"))
            await record(brain, f"sense.{i}", DETAILS[i][0], "observed", image_cues(detail=f"d{i}"))
        await record(brain, "opening", "В рассказе наступило утро.", "fiction", ["theme.city"])
        for i in range(2):
            await record(brain, f"site.{i}", SIGHTS[i], "hypothesis",
                         ["theme.city", f"topic.p{i}", *image_cues(place="bridge")])
        brain.clock.set_utc(AT)
        fast = await brain.store.load_fast_state(SCOPE)
        fast["state"]["curiosity"], fast["updated_at"] = 0.85, AT.isoformat()
        await brain.store.save_fast_state_atomic(SCOPE, fast)
        local = await brain.homeostasis.load_state(SCOPE)
        local.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(SCOPE, local)


async def sample(path, seed, *, delay=180, enabled=True, early=False):
    async with world(path, AT) as brain:
        config = Settings(seed=seed, compose_imagery=True, value_imagery=enabled)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=config)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            brain.clock.advance(minutes=30)
            originals = []
            for i in range(2):
                frame = await cycle.observe()
                view = frame.imagination
                if (frame.reading.intention or frame.outreach == "message" or view.wish or not view.composition
                        or not view.composition.image):
                    raise AssertionError((i, frame, view, view.interest, view.composition))
                image = view.composition.image
                if image.place.source_id != f"site.{i}" or image.new_pairs != ("activity_place",):
                    raise AssertionError((image.key, image.new_pairs))
                originals.append(image)
                brain.clock.advance(minutes=1)
            if (await cycle.observe()).thought_step != "ended":
                raise AssertionError("the initial train did not end")
            if early:
                for step in (5, 30, 60, 120):
                    brain.clock.set_utc(AT + timedelta(minutes=31 + step))
                    pending = await cycle.observe()
                    if pending.revisit.status != "waiting" or pending.revisit.image is not None:
                        raise AssertionError("premature return")
            brain.clock.set_utc(AT + timedelta(minutes=31 + delay))
            frame = await cycle.observe()
            if not enabled:
                if frame.status != "closed" or frame.revisit:
                    raise AssertionError("legacy study did not close")
                return None
            result = frame.revisit
            if (await cycle.observe() is not frame or frame.reading or frame.imagination or frame.outreach
                    or frame.assessment or frame.work or await brain.store.list_intentions(SCOPE)):
                raise AssertionError("changed frame or unintended action")
            selected = None
            variation = None
            if result.image is None and result.variation is not None:
                raise AssertionError("variation without return")
            if result.image is not None:
                selected, = [i for i, old in enumerate(originals) if result.image is old]
                if (not await result.is_current(brain, SCOPE, observer_id=AUTHOR)
                        or result.created_at != AT + timedelta(minutes=30 + selected)):
                    raise AssertionError("wrong source or time")
                variant = result.variation.image
                if variant:
                    if (variant.origin != "imagination" or variant.key in {old.key for old in originals}
                            or variant.activity != result.image.activity or variant.place != result.image.place
                            or variant.detail == result.image.detail):
                        raise AssertionError("changed an anchor or repeated an existing image")
                    variation = variant.key
                brain.clock.advance(minutes=1)
                if (await cycle.observe()).revisit.status != "spent" or await result.is_current(brain, SCOPE, observer_id=AUTHOR):
                    raise AssertionError("self-reinforcement")
            return {"images": [im.key for im in originals], "status": result.status, "index": selected,
                    "variation": variation, "variation_status": result.variation.status if result.variation else None,
                    "scores": [round(v.score, 6) for v in result.options], "capacity": round(result.capacity, 6)}


async def replay():
    rows = []
    totals = Counter()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        bases = {}
        for arm in ARMS:
            path = root / f"{arm}.db"
            await prepare(path, arm)
            bases[arm] = path

        async def run(arm, seed, **kwargs):
            target = root / "trial.db"
            copyfile(bases[arm], target)
            return await sample(target, seed, **kwargs)

        for seed in SEEDS:
            trials = {arm: await run(arm, seed) for arm in ARMS}
            first = trials["diagonal"]
            if any(t["images"] != first["images"] or t["capacity"] != first["capacity"] for t in trials.values()):
                raise AssertionError("mismatched opportunity or capacity")
            if trials["all"]["status"] != "tie" or trials["none"]["status"] != "weak":
                raise AssertionError(trials)
            for arm in ARMS:
                totals[trials[arm]["status"]] += 1
                if trials[arm]["variation_status"]:
                    totals["variation_" + trials[arm]["variation_status"]] += 1
            a, b = trials["diagonal"], trials["crossed"]
            if a["index"] is not None and b["index"] is not None:
                if a["index"] == b["index"]:
                    raise AssertionError("unchanged choice after reversal")
                totals["switches"] += 1
            elif {a["status"], b["status"]} != {"tie", "weak"}:
                raise AssertionError("unexpected null response")
            for arm in ARMS[:2]:
                selected = trials[arm]["index"]
                if selected is not None:
                    activity, place, detail = first["images"][selected]
                    if place != "bridge" or (activity[1:] == detail[1:]) != (arm == "diagonal"):
                        raise AssertionError("unsupported return")
                    totals[f"position_{selected}"] += 1
            rows.append({"seed": seed, "images": first["images"], "capacity": first["capacity"],
                         "variations": {a: t["variation"] for a, t in trials.items()},
                         "arms": {arm: [r["status"], r["index"], r["scores"]] for arm, r in trials.items()}})
        for arm in ARMS:
            early = await run(arm, 1001, early=True)
            if [early["status"], early["index"], early["scores"]] != rows[0]["arms"][arm]:
                raise AssertionError("polling effect")
            await run(arm, 1001, enabled=False)
        clock = {minute: await run("diagonal", 1001, delay=minute) for minute in (120, 121, 240, 360, 480)}
        if (clock[120]["status"] != "waiting" or clock[480]["status"] != "expired"
                or not clock[121]["scores"][0] > clock[240]["scores"][0] > clock[360]["scores"][0]):
            raise AssertionError(clock)
        panel = {}
        for code, answers in load("ratings").items():
            tags = ratings(code, answers)
            bases[code] = root / f"{code}.db"
            await prepare(bases[code], code, tags)
            reads, earlier = [], []
            for seed in SEEDS:
                entry = await run(code, seed)
                if entry["images"] != rows[seed - SEEDS.start]["images"]:
                    raise AssertionError("changed material")
                reads.append([seed, entry["status"], entry["index"], entry["scores"]])
                # Exploratory follow-up after the three-hour null. Fresh copies,
                # unchanged ratings/thresholds, first eligible minute.
                probe = await run(code, seed, delay=121)
                earlier.append([seed, probe["status"], probe["index"], probe["scores"], probe["variation_status"], probe["variation"]])
            panel[code] = {"curious_days": [tags[i::6].count("curiosity") for i in range(6)],
                           "counts": Counter(r[1] for r in reads), "readings": reads,
                           "exploratory_121_min": earlier, "earlier_counts": Counter(r[1] for r in earlier)}
    return {"mode": "synthetic_replay", "model_appraisals": panel, "minutes_after_second": 180, "arm_columns": ["status", "index", "scores"],
            "totals": totals, "trials": rows, "time_controls": clock, "early_poll_matches": len(ARMS),
            "disabled": len(ARMS), "passive_commits": 0}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
