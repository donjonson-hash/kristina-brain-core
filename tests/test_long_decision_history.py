"""A page boundary must not change an observer's evidence or cancel a promise."""
import json
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

from kristina_brain.future_self import Pledge, Term, preview_future
from kristina_brain.reflection import Decision


async def test_complete_history_across_pages_observers_and_restart(tmp_path, monkeypatch):
    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    future = run_path(str(examples / "future_self.py"))
    priority = run_path(str(examples / "priority_revision.py"))
    path = tmp_path / "history.db"
    question = replace(future["CASE"], want="leave")
    words, pledges = {}, {}

    async def check_history(brain, history):
        view = await preview_future(
            brain, "demo", observer_id="writer", question=question,
            decisions=history, writings=words, pledges=pledges,
        )
        assert view.status == "ok"
        assert view.prior == (("reply.first", Term("notice")),)
        refusal = next(option for option in view.options if option.proposal.key == "limit")
        assert refusal.outcomes[0].safe == ("stay", "talk")
        direction = next(d for d in view.portrait.directions if d.pair == ("honesty", "closeness"))
        assert {row[0] for row in direction.evidence} == {f"reply.{d.delivery_id}" for d in history}

        # The scope has one writer. A different reader has an empty journal even on page two.
        other = await preview_future(
            brain, "demo", observer_id="other", question=question, decisions=(), writings={}, pledges={},
        )
        assert other.status == "ok" and not other.prior
        assert not any(d.evidence for d in other.portrait.directions)

    brain = future["engine"](path)
    await brain.start()
    try:
        await priority["establish"](brain)
        await future["choose"](brain, future["CASE"], words, pledges, "notice", "first", 11)
        decisions = []
        for n in range(1, 121):
            decisions.append(await priority["act"](brain, n))
            if n == 2:
                await priority["say"](brain, decisions, priority["KEEP"], "keep", 2910)
            if n in (64, 65, 120):
                await check_history(brain, tuple(decisions))
        await brain.run_sleep_consolidation("demo")
        journal = json.dumps([words, asdict(pledges["first"]), [d.model_dump_json() for d in decisions]])
    finally:
        await brain.shutdown()

    brain = future["engine"](path)
    brain.clock.set_utc(future["START"] + timedelta(days=125))
    await brain.start()
    try:
        words, pledge, receipts = json.loads(journal)
        pledges = {"first": Pledge(pledge["partner"], pledge["topic"], Term(**pledge["term"]))}
        history = tuple(Decision.model_validate_json(item) for item in receipts)
        await check_history(brain, history)
        local = await priority["read"](brain, history)
        assert local.status == "ok" and local.statements[0].source == "reply.keep"
        assert [c.scene for c in local.conflicts] == ["visit1", "visit2"]

        # Omitting even an expired observation is not a legitimate recency filter.
        partial = await preview_future(
            brain, "demo", observer_id="writer", question=question,
            decisions=history[1:], writings=words, pledges=pledges,
        )
        assert partial.status == "incomplete" and not partial.options
        assert (await priority["read"](brain, history[1:])).status == "incomplete"
        foreign = await preview_future(
            brain, "demo", observer_id="other", question=question, decisions=history, writings={}, pledges={},
        )
        assert foreign.status == "unverified" and not foreign.options
    finally:
        await brain.shutdown()
