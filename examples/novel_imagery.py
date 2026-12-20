"""Independent banks of phrases. Only opaque role IDs enter the composition rule."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from thought_interest import AT, AUTHOR, SCOPE, passive, paths, scripted, world

from kristina_brain import Appraisal, MemorySource
from kristina_brain.composition import image_cues
from kristina_brain.interaction import Settings

ACTIVITIES = (
    ("Я нарисовала сову одной непрерывной линией.", "Я рисую сову одной непрерывной линией."),
    ("Я сочинила загадку про пуговицу.", "Я сочиняю загадку про пуговицу."),
    ("Я сложила из бумаги маленький кораблик.", "Я складываю из бумаги маленький кораблик."),
)
PLACES = (
    ("Я представляю мост между островами.", "Я на мосту между островами."),
    ("Я представляю площадь в старом городе.", "Я на площади в старом городе."),
    ("Я представляю парк на холме.", "Я в парке на холме."),
)
DETAILS = (
    ("Сквозь облака пробивался узкий луч солнца.", "Сквозь облака пробивается узкий луч солнца."),
    ("Раздался короткий металлический скрежет.", "Раздаётся короткий металлический скрежет."),
    ("Пахло мокрой листвой.", "Пахнет мокрой листвой."),
)
SEEDS = range(1001, 1009)


def render(key):
    # The renderer receives a completed key. It cannot change the selected roles.
    a, p, d = key
    return " ".join((PLACES[p][1], DETAILS[d][1], ACTIVITIES[a][1]))


async def record(brain, key, line, kind, cues, *, curious=False):
    at = brain.clock.now_utc()
    incoming = kind == "observed"
    if incoming:
        turn = await brain.ingest_message(
            scope_id=SCOPE, event_id=key, user_input=line, memory_cues=cues,
            explicit_appraisal=Appraisal("curiosity" if curious else "neutral", 0.5, line, "keep", "", ""),
        )
        if not turn["event_applied"] or turn["scheduled_intention_id"]:
            raise AssertionError("unexpected observation")
    else:
        reply = await brain.record_assistant_reply(scope_id=SCOPE, reply_id=key, reply_text=line,
                                                   memory_cues=cues, is_proactive=key == "opening")
        if not reply["accepted"]:
            raise AssertionError("rejected journal fixture")
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=key, event_id=key, observer_id=AUTHOR, author_id="host" if incoming else AUTHOR,
        kind=kind, channel="observation" if incoming else "reply", delivery_id=None if incoming else key,
        occurred_at=at,
    ))
    brain.clock.advance(minutes=1)


async def prepare(path, *, target, old=(), reverse=False, size=3):
    async with world(path, AT - timedelta(days=3)) as brain:
        # All places occur equally often. No indexed activity or detail co-occurs with them here.
        for day in range(3):
            brain.clock.set_utc(AT - timedelta(days=3-day))
            for i in range(size):
                await record(brain, f"visit.{day}.{i}", PLACES[i][1], "observed", [f"topic.p{i}"], curious=i == target)

        brain.clock.set_utc(AT - timedelta(minutes=35))
        order = list(range(size))[::-1] if reverse else list(range(size))
        for n, (a, p, d) in enumerate(reversed(old) if reverse else old):
            # A different word order in a past fictional work, outside the active graph.
            line = " ".join((ACTIVITIES[a][0], PLACES[p][1], DETAILS[d][0]))
            await record(brain, f"old.{n}", line, "fiction",
                         image_cues(activity=f"a{a}", place=f"p{p}", detail=f"d{d}"))
        for i in order:
            await record(brain, f"act.{i}", ACTIVITIES[i][0], "statement", image_cues(activity=f"a{i}"))
            await record(brain, f"sense.{i}", DETAILS[i][0], "observed", image_cues(detail=f"d{i}"))
        await record(brain, "opening", "В рассказе наступило утро.", "fiction", ["theme.city"])
        for i in order:
            await record(brain, f"site.{i}", PLACES[i][0], "hypothesis",
                         ["theme.city", f"topic.p{i}", *image_cues(place=f"p{i}")])
        brain.clock.set_utc(AT)
        fast = await brain.store.load_fast_state(SCOPE)
        fast["state"]["curiosity"], fast["updated_at"] = 0.85, AT.isoformat()
        await brain.store.save_fast_state_atomic(SCOPE, fast)
        local = await brain.homeostasis.load_state(SCOPE)
        local.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(SCOPE, local)


async def sample(path, seed, *, enabled=True):
    async with world(path, AT) as brain:
        config = Settings(seed=seed, selective_imagination=True, compose_imagery=enabled)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=config)
        pause = await cycle.recover(scripted(action="pause", minutes=30))
        if pause.imagination is not None or cycle.initial.imagination.composition is not None:
            raise AssertionError("premature composition")
        with passive(path):
            brain.clock.advance(minutes=30)
            frame = await cycle.observe()
            view = frame.imagination
            if (await cycle.observe() is not frame or frame.status == "stale" or not frame.reading
                    or frame.reading.intention or frame.outreach == "message" or view.wish
                    or await brain.store.list_intentions(SCOPE)):
                raise AssertionError("side effect or invalid reading")
            result = {"path": paths(view), "status": "quiet" if not view.branches else "off",
                      "key": None, "new_pairs": (), "available": 0, "recalled": 0}
            report = view.composition
            if not enabled or view.status == "quiet":
                if report is not None:
                    raise AssertionError("image without a selected place or opt-in")
                return result
            if not await view.is_current(brain, SCOPE, observer_id=AUTHOR):
                raise AssertionError("stale view")
            result.update(status=report.status, available=report.available, recalled=report.recalled)
            image = report.image
            if image is not None:
                key = tuple(int(value[1:]) for value in image.key)
                parts = (image.activity, image.place, image.detail)
                if (image.origin != "imagination" or tuple(p.kind for p in parts) != ("statement", "hypothesis", "observed")
                        or len({p.source_id for p in parts}) != 3 or image.place.source_id != result["path"][0][-1]
                        or image.activity.source_id != f"act.{key[0]}" or image.detail.source_id != f"sense.{key[2]}"):
                    raise AssertionError("unattributed image")
                result.update(key=key, new_pairs=image.new_pairs)
            return result


async def replay():
    from composition_controls import controls

    with TemporaryDirectory() as directory:
        root = Path(directory)
        records, by_seed = [], {}
        for target in range(3):
            for reverse in (False, True):
                base = root / f"base-{target}-{reverse}.db"
                await prepare(base, target=target, reverse=reverse)
                for seed in SEEDS:
                    copy = root / "trial.db"
                    copyfile(base, copy)
                    result = await sample(copy, seed)
                    key = result["key"]
                    if (not key or key[1] != target or result["available"] != 9 or len(result["new_pairs"]) != 3
                            or result["status"] != "created" or result["recalled"]):
                        raise AssertionError(result)
                    if by_seed.setdefault(seed, (key[0], key[2])) != (key[0], key[2]):
                        raise AssertionError("changing the place or order changed an unrelated donor")
                    records.append([target, reverse, seed, key])
                copyfile(base, copy)
                off = await sample(copy, seed, enabled=False)
                if off["status"] != "off" or off["path"] != result["path"]:
                    raise AssertionError("changed underlying selection")
        quiet = root / "neutral.db"
        await prepare(quiet, target=None)
        if (await sample(quiet, 1001))["status"] != "quiet":
            raise AssertionError("forced selection")
        matches = await controls(root / "controls")
        if matches["order_reversal"]["matched"] != matches["order_reversal"]["total"]:
            raise AssertionError("dependence on donor order")
        return {
            "mode": "private_structural_composition", "columns": ["target", "reverse", "seed", "key"],
            "key_roles": ["activity", "place", "detail"], "records": records,
            "strong": len(records), "unique": [{"key": key, "render": render(key)}
                                              for key in sorted({row[-1] for row in records})],
            "disabled": 6, "neutral": 1, "same_pairs": matches, "passive_commits": 0,
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
