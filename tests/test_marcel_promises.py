"""One delivery, multiple readings. Revisions never manufacture a second original receipt."""
from dataclasses import replace
from pathlib import Path

import pytest

from kristina_brain import MemorySource
from kristina_brain.commitment_parts import Clause
from kristina_brain.promises import Event, Term


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import marcel_promises
    return marcel_promises


async def seed(brain, demo, text, **kwargs):
    await brain.ingest_message(scope_id="marcel", event_id="question", user_input="Ты будешь ждать?")
    seal = demo.window_cue(text, 1, **kwargs)
    saved = await brain.record_assistant_reply(
        scope_id="marcel", reply_id="reply.window", reply_text=text, memory_cues=["rf1.other", seal],
    )
    assert saved["accepted"]
    await brain.record_memory_source("marcel", source=MemorySource(
        source_id="reply.window", event_id="reply.window", observer_id="kristina", author_id="kristina",
        delivery_id="window", channel="reply", kind="statement", occurred_at=brain.clock.now_utc(),
    ))


async def test_one_receipt_after_restart_and_private_continuations(tmp_path, demo):
    path = tmp_path / "one.db"
    text = " ".join(demo.QUOTES.values())
    brain = demo._engine(path)
    await brain.start()
    try:
        await seed(brain, demo, text)
        await brain.run_sleep_consolidation("marcel")
    finally:
        await brain.shutdown()

    before = path.read_bytes()
    report = await demo.replay_promises(path, text)
    assert path.read_bytes() == before
    initial = report["initial"]
    assert set(initial) == {"visit", "explain"}
    assert initial["visit"]["due"]["when"] == "visit_possible"
    cases = report["controls"]
    assert cases["silence"]["records"] == initial
    assert all(case["restart_equal"] for case in cases.values())
    arrived, kept = cases["visit"]["timeline"]
    assert arrived["records"]["visit"]["due"] == {"action": "visit", "when": None}
    assert kept["records"]["visit"]["status"] == "kept"
    assert kept["records"]["explain"] == initial["explain"]
    offered, agreed = cases["changed"]["timeline"]
    assert offered["records"]["visit"]["due"] == initial["visit"]["due"]
    assert agreed["records"]["visit"]["original"] == initial["visit"]["due"]
    assert agreed["records"]["visit"]["due"]["action"] == "call_instead"
    assert agreed["records"]["explain"] == initial["explain"]
    explained, confirmed = cases["explained"]["timeline"]
    assert explained["records"]["explain"]["status"] == "active"
    assert confirmed["records"]["explain"]["status"] == "kept"
    assert confirmed["records"]["visit"] == initial["visit"]
    assert cases["unconfirmed"]["status"] == "unverified"
    assert not cases["unconfirmed"]["records"]


async def test_no_invented_promise_no_substitution_and_no_breach_before_the_trigger(tmp_path, demo):
    quotes = {**demo.QUOTES, "wait": "Я не обещаю ждать тебя всю жизнь."}
    text = " ".join(quotes.values())
    with pytest.raises(ValueError):
        Clause("wait", quotes["wait"], "promise", Term("wait"))
    with pytest.raises(ValueError):
        Clause("visit", quotes["visit"], "conditional", Term("visit"))
    with pytest.raises(ValueError):
        Clause("visit", "Я обещаю приехать, если разрешат.", "promise", Term("visit"))

    brain = demo._engine(tmp_path / "case.db")
    await brain.start()
    try:
        await seed(brain, demo, text, quotes=quotes)
        source = demo._statement(text, quotes)
        status, records = await source.replay(brain, "marcel", "kristina")
        assert status == "ok"
        visit = records["visit"]
        assert not visit.cues("marcel", "kristina", 2, Event(
            "too.early", visit.origin, "breach", visit.version, "Подтверждаю, что обещание нарушено.",
        ))
        for altered in (replace(source, partner="another"), replace(source, text=text + " Дополнение."),
                        replace(source, clauses=source.clauses[:-1])):
            assert await altered.replay(brain, "marcel", "kristina") == ("unverified", {})
        event = await demo._append(brain, visit, "trigger")
        status, states = await source.replay(brain, "marcel", "kristina", (event,))
        assert status == "ok" and states["visit"].due == Term("visit")
        assert await source.replay(brain, "marcel", "kristina") == ("incomplete", {})
        wrong = replace(event, origin=records["explain"].origin)
        assert await source.replay(brain, "marcel", "kristina", (wrong,)) == ("unverified", {})
        await brain.clear_expectations("marcel")
        assert await source.replay(brain, "marcel", "kristina", (event,)) == ("unverified", {})
    finally:
        await brain.shutdown()
