"""Unknown conditions, prior obligations and revisions must not be conflated."""
import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import future_self as mod

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-future-self.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "future_self.py"))


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda r: r["id"])
def test_independent_paths(case):
    paths = tuple(mod.Path(k, change, tuple(acts)) for k, change, acts in case["paths"])
    future = mod.Future(case["id"], paths, tuple(case["yes"]), tuple(case["no"]))
    prior = tuple(mod.Term(*t) for t in case["prior"])
    result = mod.compare(future, prior, mod.Term(*case["new"]) if case["new"] else None)
    for key in ("before", "safe", "possible"):
        assert list(getattr(result, key)) == case[key]
    assert result.change == case["change"]
    assert set(result.safe) <= set(result.possible) <= set(result.possible_before)
    assert set(result.lost) == set(case["before"]) - set(case["safe"])


def test_no_relabeling_condition_refusal_or_duplicated_paths(demo):
    visit = demo["VISIT"]
    for text in ("Я обещаю приехать.", "Я не обещаю приехать.", "Я приеду, если откроют зал.",
                 "Я обещаю приехать, если откроют зал, если захочу.", "Я обещаю приехать, когда откроют зал."):
        with pytest.raises(ValueError):
            replace(visit, text=text)
    with pytest.raises(ValueError):
        replace(visit, term=mod.Term("visit"))
    with pytest.raises(ValueError):
        mod.Future("ambiguous", (demo["TALK"], demo["TALK"]))
    with pytest.raises(ValueError):
        mod.Future("invalid", (), ("hall",), ("hall",))


async def test_change_of_mind_retains_previous_commitments_across_restart(tmp_path, demo):
    rows = {r["id"]: r for r in await demo["replay"](tmp_path / "story.db")}
    before = rows["before"]["options"]
    assert before[0]["serves_now"] and before[1]["serves_now"]
    assert before[0]["outcomes"][0]["change"] == "closed"
    assert before[1]["outcomes"][0]["change"] == "open"
    assert before[3]["outcomes"][0]["change"] == "uncertain"
    assert before[4]["outcomes"][0]["change"] == "open"
    assert not rows["changed"]["options"][0]["serves_now"]
    assert rows["promised"]["prior"] == rows["changed"]["prior"] == rows["refused"]["prior"]
    assert not rows["other"]["prior"]
    assert all(o["serves_now"] is None for o in rows["unknown"]["options"])
    assert len(rows["restart"]["prior"]) == 2
    assert rows["restart"]["options"] == rows["both"]["options"]
    later, opened, cancelled, offline, trapped = rows["restart"]["options"][2]["outcomes"]
    assert later["pending"] == ("hall",) and later["possible"] == ("stay", "talk")
    assert opened["safe"] == ("stay",) and cancelled["safe"] == ("talk",)
    assert not offline["possible_before"] and not offline["lost"]
    assert trapped["change"] == "unavailable"


async def test_complete_receipts_before_topic_filter_and_read_only(tmp_path, demo):
    brain = demo["engine"](tmp_path / "ledger.db")
    await brain.start()
    try:
        words, pledges, case = {}, {}, demo["CASE"]
        args = demo["inputs"](case, words, pledges)

        async def preview(**patch):
            return await mod.preview_future(brain, "demo", **(args | patch))

        initial = await preview()
        assert initial.delivery("demo", key="notice", delivery_id="a", text=demo["VISIT"].text) == ([], None)
        assert not await initial.is_current(brain, "demo", **(args | dict(question=replace(case, want=None))))
        await demo["choose"](brain, case, words, pledges, "notice", "a", 1)
        assert not await initial.is_current(brain, "demo", **args)
        await demo["choose"](brain, replace(case, topic="tour"), words, pledges, "fixed", "b", 2)
        state = await brain.store.get_dialogue_state("demo")
        goals = await brain.goals("demo")
        assert (await preview()).prior == (("reply.a", mod.Term("notice")),)
        assert (await preview(question=replace(case, topic="tour"))).prior == (("reply.b", mod.Term("season")),)
        assert (await preview(pledges={"a": pledges["a"]})).status == "incomplete"
        for fake in (replace(pledges["a"], partner="other"), replace(pledges["a"], topic="tour"),
                     replace(pledges["a"], term=mod.Term("notice", "hall"))):
            view = await preview(pledges=pledges | dict(a=fake))
            assert view.status == "unverified" and not view.options
        assert (await preview(writings=words | dict(a=words["b"]))).status == "unverified"
        assert state == await brain.store.get_dialogue_state("demo") and goals == await brain.goals("demo")
        brain.clock.set_utc(demo["START"])
        assert (await preview()).status == "unverified"
    finally:
        await brain.shutdown()


async def test_no_invented_recipient_for_old_promises_and_no_silent_deletion(tmp_path, demo):
    brain = demo["engine"](tmp_path / "old.db")
    await brain.start()
    try:
        case = demo["CASE"]
        words, pledges = {}, {}
        args = demo["inputs"](case, words, pledges)
        await demo["choose"](brain, case, words, pledges, "notice", "a", 1)
        for n, text in enumerate(("Мой идеал — оставаться рядом.", "Я отказываюсь от своего идеала.",
                                  "Я обещаю позвонить вечером."), 2):
            view = await mod.preview_future(brain, "demo", **args)
            assert view.prior == (("reply.a", mod.Term("notice")),)
            key = f"step{n}"
            cues = view.portrait.delivery_cues("demo", observer_id="writer", delivery_id=key, text=text)
            brain.clock.advance(minutes=1)
            await demo["send"](brain, key, text, cues, n)
            words[key] = text
        assert (await mod.preview_future(brain, "demo", **args)).status == "incomplete"
        pledges[key] = mod.Pledge("friend", "theatre", mod.Term("call"))
        assert (await mod.preview_future(brain, "demo", **args)).status == "unverified"
    finally:
        await brain.shutdown()
