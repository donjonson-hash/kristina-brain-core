"""Learn from unattributed reactions, then compare previously withheld alternatives."""
from __future__ import annotations

import asyncio
import json
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from affect_cards import KEYS
from image_affect_probe import ratings
from topic_choice_probe import AT, AUTHOR, SCOPE, SITES, passive, prepare, world

from kristina_brain.image_affect import Feeling
from kristina_brain.scene_preferences import open_study

ROLES = ("activity", "place", "detail")


def key(image):
    return tuple(int(label[1:]) for label in image.key)


def context(image, axis):
    values = key(image)
    return values[:axis] + values[axis+1:]


async def train(study, codes, *, omit=(), reverse=False, rotation=None, neutral=False):
    for block in (0, 1):
        async def judge(image, b=block):
            indices = list(key(image))
            if rotation is not None:
                # Move reactions together with the stimulus. No value has a preferred index.
                indices[rotation] = (indices[rotation] - 1) % 3
            return Feeling.parse("n0" if neutral else codes[b, KEYS.index(tuple(indices)), 2])

        for image in reversed(study.images) if reverse else study.images:
            if image.key not in omit:
                await study.assess(block, image, judge)


def reading(study):
    report = {}
    for role in ROLES:
        result = study.preference(role)
        report[role] = {"status": result.status, "selected": result.selected,
                        "contexts": result.contexts, "wins": result.wins}
    return report


async def decide(study, role, excluded):
    axis = ROLES.index(role)
    candidates = tuple(im for im in study.images if im.key in excluded)
    selected = await study.choose(role, candidates)
    for order in permutations(candidates):
        if order != candidates and await study.choose(role, order) is not selected:
            raise AssertionError("presentation order changed the choice")
    if selected is None:
        return None
    return key(selected)[axis]


def validation(codes, axis, values, selected):
    # Only access these answers after committing the decision.
    if selected is None:
        return None
    result = []
    for block in (0, 1):
        strengths = []
        for label in SITES:
            scene = (*values[:axis], label, *values[axis:])
            feeling = Feeling.parse(codes[block, KEYS.index(scene), 2])
            strengths.append(feeling.strength if feeling.kind == "joy" else 0)
        best_other = max(n for i, n in enumerate(strengths) if i != selected)
        diff = strengths[selected] - best_other
        result.append(["win" if diff > 0 else "loss" if diff < 0 else "tie", strengths])
    return result


async def replay(root):
    path, saved = root / "city.db", root / "checkpoints.json"
    await prepare(path, (0, 0, 0), SITES, SITES)
    codes, _ = ratings()
    folds, checkpoints = [], []
    async with world(path, AT) as brain:
        with passive(path):
            async def fresh():
                return await open_study(brain, SCOPE, observer_id=AUTHOR)

            base = await fresh()
            cold = reading(base)
            if any(v["selected"] for v in cold.values()):
                raise AssertionError("pre-existing favourite")
            await train(base, codes)
            full = reading(base)
            controls = {}
            for name, args in (("reverse", {"reverse": True}), ("neutral", {"neutral": True})):
                trial = await fresh()
                await train(trial, codes, **args)
                controls[name] = reading(trial)
            if controls["reverse"] != full or any(v["selected"] for v in controls["neutral"].values()):
                raise AssertionError("order dependence or forced preference")
            for axis, role in enumerate(ROLES):
                rotated = await fresh()
                await train(rotated, codes, rotation=axis)
                original = full[role]["selected"]
                expected = original[0]+str((int(original[1:])+1) % 3) if original else None
                moved = rotated.preference(role).selected
                if expected != moved:
                    raise AssertionError("value ID determined the choice")
                controls["rotate_" + role] = moved

                for values in sorted({context(im, axis) for im in base.images}):
                    study = await fresh()
                    excluded = {im.key for im in study.images if context(im, axis) == values}
                    await train(study, codes, omit=excluded)
                    if study.preference(role).contexts != 8:
                        raise AssertionError("incorrect training field")
                    selection = await decide(study, role, excluded)
                    checkpoints.append(study.checkpoint())
                    folds.append({"role": role, "context": values, "selected": selection,
                                  "validation": validation(codes, axis, values, selection)})
            # Exploratory stress test after examining the primary comparisons.
            # Remove a whole place or activity (nine images), not just a single triple.
            transfer = []
            for axis in (1, 0):
                for value in SITES:
                    study = await fresh()
                    excluded = {im.key for im in study.images if key(im)[axis] == value}
                    await train(study, codes, omit=excluded)
                    pref = study.preference("detail")
                    if pref.contexts != 6:
                        raise AssertionError("partial exclusion")
                    choices = []
                    for other in SITES:
                        group = {im.key for im in study.images if im.key in excluded and key(im)[1-axis] == other}
                        choices.append(await decide(study, "detail", group))
                    transfer.append({"excluded_role": ROLES[axis], "excluded_value": value,
                                     "choices": choices, "wins": pref.wins})
            if await brain.store.list_intentions(SCOPE):
                raise AssertionError("preference created an intention")
            saved.write_text(json.dumps(checkpoints), encoding="utf-8")

    async with world(path, AT) as brain:
        with passive(path):
            clean = await open_study(brain, SCOPE, observer_id=AUTHOR)
            if reading(clean) != cold:
                raise AssertionError("leaked study into unassisted restart")
            for fold, checkpoint in zip(folds, json.loads(saved.read_text(encoding="utf-8")), strict=True):
                study = await open_study(brain, SCOPE, observer_id=AUTHOR, checkpoint=checkpoint)
                axis = ROLES.index(fold["role"])
                excluded = {im.key for im in study.images if context(im, axis) == fold["context"]}
                if await decide(study, fold["role"], excluded) != fold["selected"]:
                    raise AssertionError("restart changed decision")
    return {"cold": cold, "full": full, "controls": controls, "folds": folds,
            "detail_transfer": transfer, "matched_after_restart": len(folds), "orders_per_fold": 6, "passive_commits": 0}


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(asyncio.run(replay(Path(directory))), indent=2))
