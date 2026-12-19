"""Only verified events can change an obligation. Consequences outlive the missed window."""
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import future_self as future
from kristina_brain.promises import Record, Term

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-promises.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "promises.py"))


@pytest.mark.parametrize("case", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda r: r["id"])
def test_independent_histories(demo, case):
    initial = Term("visit", "hall") if case["start"] == "visit" else Term("season")
    state = Record("original", initial, "original", initial, "start")
    for i, kind in enumerate(case["events"]):
        state = state.advance(demo["message"](state, kind, i), f"link{i}")
        if state is None:
            break
    assert (state.status if state else "invalid") == case["status"]
    assert (state.due.action if state and state.due else None) == case["due"]


@asynccontextmanager
async def setup(tmp_path, demo, *, second=False):
    brain = demo["engine"](tmp_path / "test.db")
    await brain.start()
    try:
        q = demo["CASE"]
        args = demo["inputs"](q, {}, {}) | dict(events=())
        await demo["choose"](brain, q, args["writings"], args["pledges"], "fixed", "first", 1)
        if second:
            await demo["choose"](brain, q, args["writings"], args["pledges"], "fixed", "second", 2)
        yield brain, args
    finally:
        await brain.shutdown()


async def test_eight_threads_and_persistence(tmp_path, demo):
    stories = await demo["replay"](tmp_path)
    for name in ("silence", "declined", "withdrawn"):
        last = stories[name][-1]
        assert last["record"]["due"]["action"] == "season" and last["paths"]["before"] == ("stay",)
    assert stories["silence"][-1]["record"]["pending"]["kind"] == "offer"
    original, blocked, proposed, accepted, kept = stories["changed"]
    assert original["paths"] == blocked["paths"] == proposed["paths"]
    assert accepted["record"]["original"]["action"] == "season"
    assert accepted["paths"]["before"] == ("stay", "talk")
    assert kept["record"]["status"] == "kept" and kept["paths"]["before"] == ("stay", "talk", "silent")
    assert stories["released"][-1]["record"]["status"] == "released"
    assert stories["conditional"][0]["paths"]["pending"] == ("hall",)
    assert stories["conditional"][1]["paths"]["possible"] == ("stay",)
    repair = stories["repair"]
    assert repair[-1]["record"] == repair[-2]["record"]
    assert not repair[3]["record"]["acknowledged"] and repair[4]["record"]["acknowledged"]
    assert not repair[5]["record"]["repaired"] and repair[6]["record"]["repaired"]
    assert all(r["record"]["status"] == "breached" for r in repair[2:])
    assert repair[-1]["record"]["impact"]["text"] == demo["LINES"]["impact"]


@pytest.mark.parametrize(("author", "kind"), [("other", "confirmed"), ("friend", "observed")])
async def test_wrong_speaker_or_unconfirmed_answer_cannot_release(tmp_path, demo, author, kind):
    async with setup(tmp_path, demo) as (brain, args):
        await demo["append"](brain, args, "release", 2)
        await demo["append"](brain, args, "accept", 3, author=author, evidence=kind)
        view = await future.preview_future(brain, "demo", **args)
        assert view.status == "unverified" and not view.records and not view.options


async def test_replacement_is_local_even_for_identical_terms(tmp_path, demo):
    async with setup(tmp_path, demo, second=True) as (brain, args):
        await demo["append"](brain, args, "offer", 3)
        await demo["append"](brain, args, "accept", 4)
        view = await future.preview_future(brain, "demo", **args)
        assert view.prior == (("reply.first", Term("notice")), ("reply.second", Term("season")))
        assert view.options[2].outcomes[0].before == ("stay",)
        assert not view.event_cues("demo", replace(demo["message"](view.records[0], "kept", 5),
                                                   target="reply.first"))
        await demo["append"](brain, args, "kept", 5, index=1)
        assert not await view.is_current(brain, "demo", **args)
        assert (await future.preview_future(brain, "demo", **args)).prior == (("reply.first", Term("notice")),)


async def test_stale_consent_missing_or_rewritten_journal_and_future_date(tmp_path, demo):
    async with setup(tmp_path, demo) as (brain, args):
        await demo["append"](brain, args, "offer", 2)
        await demo["append"](brain, args, "withdraw", 3)
        await demo["append"](brain, args, "release", 4)
        view = await future.preview_future(brain, "demo", **args)
        answer = demo["message"](view.records[0], "accept", 5)
        assert not view.event_cues("demo", replace(answer, target="reply.event2"))
        assert not view.event_cues("demo", replace(answer, text="Хорошо."))
        assert not view.event_cues("other", answer)
        await demo["append"](brain, args, "accept", 5)
        offer, withdrawal, request, consent = args["events"]
        for journal in ((), (offer, request, consent), (offer, withdrawal, request), (consent, request, withdrawal, offer),
                        (replace(offer, replacement=Term("season")), withdrawal, request, consent),
                        (replace(offer, text="Предлагаю вместо этого уехать."), withdrawal, request, consent),
                        (offer, withdrawal, request, replace(consent, target=offer.source))):
            bad = await future.preview_future(brain, "demo", **(args | dict(events=journal)))
            assert bad.status in ("incomplete", "unverified") and not bad.options
        brain.clock.set_utc(demo["START"] + demo["timedelta"](minutes=4))
        assert (await future.preview_future(brain, "demo", **args)).status == "unverified"


async def test_new_dialogue_turn_inside_read_discards_options(tmp_path, demo, monkeypatch):
    async with setup(tmp_path, demo) as (brain, args):
        await demo["append"](brain, args, "release", 2)
        replay = future.replay_events

        async def race(*a, **kw):
            result = await replay(*a, **kw)
            await brain.ingest_message(scope_id="demo", event_id="next", user_input="Подожди.")
            return result

        monkeypatch.setattr(future, "replay_events", race)
        view = await future.preview_future(brain, "demo", **args)
        assert view.status == "stale" and not view.options and not view.records


async def test_open_pledge_still_accepts_changes_after_64_events(tmp_path, demo):
    async with setup(tmp_path, demo) as (brain, args):
        for minute in range(2, 66, 2):
            await demo["append"](brain, args, "offer", minute)
            await demo["append"](brain, args, "withdraw", minute + 1)
        await demo["append"](brain, args, "release", 66)
        pending = await future.preview_future(brain, "demo", **args)
        assert pending.event_count == 65 and pending.records[0].pending.kind == "release"
        assert pending.prior == (("reply.first", Term("season")),)
        await demo["append"](brain, args, "accept", 67)
        released = await future.preview_future(brain, "demo", **args)
        assert released.status == "ok" and not released.prior
        partial = await future.preview_future(brain, "demo", **(args | dict(events=args["events"][2:])))
        assert partial.status == "incomplete" and not partial.records
