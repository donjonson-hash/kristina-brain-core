"""No external event decides a speaker's relationship with their past."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import self_forgiveness as mod


@pytest.fixture
def demo(monkeypatch):
    root = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    return run_path(str(root / "self_forgiveness.py"))


async def test_independence_reconsideration_and_restart(tmp_path, demo):
    paths = await demo["replay"](tmp_path)
    unsaid, waiting, early, revisit = (paths[k] for k in ("unsaid", "waiting", "early", "revisit"))
    assert unsaid[-1]["record"]["repaired"]
    assert all(row["position"]["forgiveness"] is None for row in unsaid)
    assert waiting[3]["position"]["regret"] == "expressed"
    assert waiting[3]["position"]["acceptance"] == "accepted"
    assert waiting[3]["position"]["forgiveness"] is None
    assert all(row["position"]["forgiveness"] == "not_ready" for row in waiting[4:])
    assert waiting[-1]["position"]["history"] == waiting[-2]["position"]["history"]
    assert waiting[-1]["position"]["conversation"] == "paused"
    assert waiting[-1]["position"]["return_status"] == "paused"
    assert unsaid[-1]["position"]["return_status"] == "unrequested"
    space = paths["space"]
    assert [s["position"]["return_status"] for s in space[2:]] == [
        "paused", "paused", "consider", "user_requested_space", "consider",
    ]
    assert all(s["position"]["forgiveness"] == "forgiven" for s in space[3:])
    assert all(s["record"] == space[1]["record"] for s in space[2:])
    assert space[-1]["position"]["history"] == space[-2]["position"]["history"]
    assert early[2]["position"]["forgiveness"] == "forgiven"
    assert early[1]["targets"] == early[2]["targets"] and "acknowledge" in early[2]["targets"]
    assert early[1]["record"] == early[2]["record"]
    assert early[-1]["record"]["repaired"] and early[-1]["record"]["status"] == "breached"
    assert revisit[-1]["position"]["forgiveness"] == "uncertain"
    assert revisit[-1]["position"]["conversation"] == "reopened"
    assert revisit[-1]["position"]["regret"] == "expressed"
    assert revisit[-1]["position"]["acceptance"] == "accepted"
    assert all(r["record"] == revisit[1]["record"] for r in revisit[2:])


async def test_identical_promises_missing_journal_wrong_words_and_late_source(tmp_path, demo):
    brain = demo["engine"](tmp_path / "siblings.db")
    await brain.start()
    args = demo["inputs"](demo["CASE"], {}, {}) | dict(events=())
    words = []

    async def read(origin="reply.original", **changes):
        params = args | dict(origin=origin, statements=tuple(words)) | changes
        return await mod.preview_position(brain, "demo", **params)

    try:
        for minute, receipt in enumerate(("original", "second"), 1):
            await demo["choose"](brain, demo["CASE"], args["writings"], args["pledges"], "fixed", receipt, minute)
        assert (await read()).status == "no_breach"
        await demo["append"](brain, args, "breach", 3)
        await demo["append"](brain, args, "breach", 4, index=1)
        await demo["say"](brain, args, words, "wait", 5)
        assert (await read()).forgiveness == "not_ready"
        assert (await read("reply.second", statements=())).forgiveness is None
        assert (await read("reply.second")).status == "incomplete"
        assert (await read(statements=())).status == "incomplete"
        assert (await read(events=())).status == "incomplete"
        fake = replace(words[0], text=demo["LINES"]["forgive"])
        bad = await read(statements=(fake,))
        assert bad.status == "unverified" and not bad.history and bad.forgiveness is None
        current = await read()
        for line in ("Я тебя прощаю.", "Я хочу простить себя.", "«Я прощаю себя за этот поступок.»",
                     "Ты должна себя простить.", "Я прощаю себя за этот поступок?"):
            assert not current.delivery_cues("demo", "writer", mod.Statement("next", line))
        assert not current.delivery_cues("wrong", "writer", replace(fake, delivery_id="new"))
        with pytest.raises(ValueError, match="source_id"):
            current.delivery_cues("demo", "writer", replace(fake, delivery_id="a" * 91))
        brain.clock.set_utc(demo["START"] + demo["timedelta"](minutes=4))
        assert (await read()).status == "unverified"
    finally:
        await brain.shutdown()


async def test_observation_cannot_speak_for_owner(tmp_path, demo):
    brain = demo["engine"](tmp_path / "other.db")
    await brain.start()
    args = demo["inputs"](demo["CASE"], {}, {}) | dict(events=())
    try:
        await demo["choose"](brain, demo["CASE"], args["writings"], args["pledges"], "fixed", "original", 1)
        await demo["append"](brain, args, "breach", 2)
        view = await mod.preview_position(brain, "demo", origin="reply.original", statements=(), **args)
        line = mod.Statement("third", demo["LINES"]["forgive"])
        cues = view.delivery_cues("demo", "writer", line)
        assert cues
        brain.clock.advance(minutes=1)
        await demo["observe"](brain, "reply.third", line.text, cues, 3, author="friend", kind="confirmed")
        state = await mod.preview_position(brain, "demo", origin="reply.original", statements=(line,), **args)
        assert state.status == "unverified" and state.forgiveness is None
    finally:
        await brain.shutdown()


async def test_one_delivery_cannot_be_two_incompatible_statements(tmp_path, demo):
    brain = demo["engine"](tmp_path / "collision.db")
    await brain.start()
    args = demo["inputs"](demo["CASE"], {}, {}) | dict(events=())
    try:
        await demo["choose"](brain, demo["CASE"], args["writings"], args["pledges"], "fixed", "original", 1)
        await demo["append"](brain, args, "breach", 2)
        prior = await mod.preview_future(brain, "demo", **args)
        view = await mod.preview_position(brain, "demo", origin="reply.original", statements=(), **args)
        statement = mod.Statement("third", demo["LINES"]["forgive"])
        event = mod.Event("reply.third", "reply.original", "acknowledge", prior.records[0].breach,
                          "Я нарушила обещание и принимаю ответственность за последствия.")
        cues = prior.event_cues("demo", event) + view.delivery_cues("demo", "writer", statement)
        assert len(cues) == 4
        brain.clock.advance(minutes=1)
        await demo["send"](brain, "third", event.text, cues, 3)
        args["events"] += (event,)
        assert (await mod.preview_future(brain, "demo", **args)).records[0].acknowledged
        result = await mod.preview_position(brain, "demo", origin="reply.original", statements=(statement,), **args)
        assert result.status == "unverified" and not result.history and not result.forgiveness
    finally:
        await brain.shutdown()


async def test_host_changes_while_reading_and_pause_expiry(tmp_path, demo, monkeypatch):
    brain = demo["engine"](tmp_path / "stale.db")
    await brain.start()
    args = demo["inputs"](demo["CASE"], {}, {}) | dict(events=())
    try:
        await demo["choose"](brain, demo["CASE"], args["writings"], args["pledges"], "fixed", "original", 1)
        await demo["append"](brain, args, "breach", 2)
        words = []
        await demo["say"](brain, args, words, "return", 3)
        await brain.record_assistant_reply(scope_id="demo", reply_id="break", reply_text="До завтра.", pause_hours=24)
        params = args | dict(origin="reply.original", statements=tuple(words))
        earlier = await mod.preview_position(brain, "demo", **params)
        assert earlier.return_status == "user_requested_space"
        brain.clock.advance(minutes=1441)
        assert not await earlier.is_current(brain, "demo", **params)
        current = await mod.preview_position(brain, "demo", **params)
        assert current.turn == earlier.turn and current.return_status == "consider"
        replay = mod._replay
        read = brain.store.get_dialogue_state

        async def mutate(scope):
            dialogue = await read(scope)
            args["writings"].clear()
            return dialogue

        async def intercept(*a, **kw):
            result = await replay(*a, **kw)
            monkeypatch.setattr(brain.store, "get_dialogue_state", mutate)
            return result

        monkeypatch.setattr(mod, "_replay", intercept)
        bad = await mod.preview_position(brain, "demo", **params)
        assert bad.status == "stale" and not bad.history and bad.return_status == "unavailable"
    finally:
        await brain.shutdown()
