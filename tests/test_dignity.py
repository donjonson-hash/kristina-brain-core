"""Changing another person's words alone must never manufacture a first-person assessment."""
import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import dignity as mod
from kristina_brain.future_self import preview_future

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-dignity.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "dignity.py"))


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda c: c["id"])
def test_independent_panel(case, demo):
    view = mod.Dignity("ok", "writer", "friend")
    for i, code in enumerate(case["events"]):
        source = f"other{i}" if code in demo["PARTNER"] else f"reply.own{i}"
        view = view._next("demo", i, mod.Line(source, demo["LINES"][code]))
        assert view is not None
    for key in ("feedback", "judgment", "respect", "disagreement"):
        assert getattr(view, key) == case[key]


async def test_matched_scenes_and_reconsideration(tmp_path, demo):
    stories = await demo["replay"](tmp_path)
    for key in ("silence", "praise", "criticism", "disappointment", "pressure"):
        row = stories[key][-1]
        assert row["judgment"] == "stand" and row["respect"] == "intact"
        assert row["history"][:2] == stories["silence"][-1]["history"]
    assert stories["praise"][-1]["disagreement"] is False
    assert stories["criticism"][-1]["disagreement"] is True
    assert stories["disappointment"][-1]["disagreement"] is None
    assert stories["uncertain"][-1]["respect"] is None and stories["uncertain"][-1]["judgment"] is None
    assert stories["doubt"][-3]["respect"] == "shaken"
    assert [x["judgment"] for x in stories["change"][-3:]] == ["stand", "unsure", "mistake"]
    assert stories["change"][-1]["respect"] == "intact"
    assert stories["pressure"][-1]["history"] == stories["pressure"][-2]["history"]
    assert stories["pressure"][-1]["chain"] == stories["pressure"][-2]["chain"]
    assert all(r["conversation"] == "paused" and r["forgiveness"] == "not_ready" for r in stories["breach"])
    assert stories["breach"][-1]["judgment"] == "mistake" and stories["breach"][-1]["respect"] == "intact"


async def test_ordinary_choice_needs_execution_and_later_outcome_is_not_a_verdict(tmp_path, demo):
    brain = demo["engine"](tmp_path / "decision.db")
    await brain.start()
    try:
        case = await demo["ordinary"](brain, execute=False)
        lines = []

        async def read(**override):
            return await mod.preview_dignity(brain, "demo", **(demo["params"](case, lines) | override))

        assert (await read()).status == "unexecuted"
        await demo["confirm"](brain, case, 1)
        initial = await read()
        assert initial.anchor == "act1"
        await demo["record"](brain, case, lines, "disapprove", 24)
        assert not await initial.is_current(brain, "demo", case=case, lines=tuple(lines))
        before = await read()
        assert (await read(partner_id="another")).status == "unverified"
        assert (await read(lines=())).status == "incomplete"
        assert (await read(lines=(replace(lines[0], text=demo["LINES"]["approve"]),))).status == "unverified"
        await demo["observe"](brain, "later", "Мы стали реже общаться.",
                              case.outcome_cues("demo", effects=(0, 0, 0, -1)), 25, author=case.partner_id)
        assert (await read()).status == "unverified"
        brain.clock.advance(minutes=2)
        later = await read()
        assert later.status == "ok" and later.history == before.history and later.judgment is None
        for i, text in enumerate(("Ты должна себя уважать.", "«Я сохраняю уважение к себе.»",
                                  "Я считаю свой поступок ошибкой?", "Он сказал, что я плохой человек.")):
            line = mod.Line(f"reply.x{i}", text)
            assert not later.cues("demo", author_id="writer", line=line)
            assert not later.cues("demo", author_id=case.partner_id, line=line)
    finally:
        await brain.shutdown()


@pytest.mark.parametrize(("author", "kind"), [("other", "confirmed"), ("kris", "reported"), ("kris", "observed")])
async def test_unverified_reaction_invalidates_whole_snapshot(tmp_path, demo, author, kind):
    brain = demo["engine"](tmp_path / "feedback.db")
    await brain.start()
    try:
        case = await demo["ordinary"](brain)
        lines = []
        await demo["record"](brain, case, lines, "intact", 24)
        await demo["record"](brain, case, lines, "label", 25, author=author, kind=kind)
        result = await mod.preview_dignity(brain, "demo", **demo["params"](case, lines))
        assert result.status == "unverified" and not result.history and result.respect is None
    finally:
        await brain.shutdown()


async def test_provenance_and_accountability_survive_a_change_of_mind(tmp_path, demo):
    brain = demo["engine"](tmp_path / "breach.db")
    await brain.start()
    try:
        case, args = await demo["missed"](brain)
        base = {k: v for k, v in args.items() if k not in ("origin", "statements")}
        original = await preview_future(brain, "demo", **base)
        lines = []
        for minute, key in enumerate(("disappointed", "mistake", "intact"), 10):
            await demo["record"](brain, case, lines, key, minute)
        final = await preview_future(brain, "demo", **base)
        assert original.records == final.records and original.options == final.options
        assert final.records[0].impact and "acknowledge" in final.records[0].targets()
        assert final.records[0].status == "breached" and not final.records[0].repaired
        for missing in (replace(case, statements=()), replace(case, events=())):
            broken = await mod.preview_dignity(brain, "demo", **demo["params"](missing, lines))
            assert broken.status != "ok" and broken.respect is None
        await demo["record"](brain, case, lines, "unsure", 14, extra=("sf1.act.foreign",))
        conflict = await mod.preview_dignity(brain, "demo", **demo["params"](case, lines))
        assert conflict.status == "unverified" and not conflict.history
    finally:
        await brain.shutdown()


async def test_interrupted_read_and_stale_delivery(tmp_path, demo, monkeypatch):
    brain = demo["engine"](tmp_path / "stale.db")
    await brain.start()
    try:
        case = await demo["ordinary"](brain)
        params = demo["params"](case, [])
        view = await mod.preview_dignity(brain, "demo", **params)
        voice = mod.Line("reply.myself", demo["LINES"]["intact"])
        assert not view.cues("different", author_id="writer", line=voice)
        assert not view.cues("demo", author_id="kris", line=voice)
        before = mod._read

        async def race(*a, **kw):
            value = await before(*a, **kw)
            await brain.ingest_message(scope_id="demo", event_id="interrupt", user_input="Ещё вопрос.")
            return value

        with monkeypatch.context() as patch:
            patch.setattr(mod, "_read", race)
            stale = await mod.preview_dignity(brain, "demo", **params)
            assert stale.status == "stale" and not stale.history
        brain.clock.advance(minutes=3)
        await demo["send"](brain, "myself", voice.text, view.cues("demo", author_id="writer", line=voice), 24)
        invalid = await mod.preview_dignity(brain, "demo", **(params | dict(lines=(voice,))))
        assert invalid.status == "unverified" and invalid.respect is None
    finally:
        await brain.shutdown()
