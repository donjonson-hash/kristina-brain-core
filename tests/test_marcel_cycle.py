"""The window exchange travels through one decision, one source and separate futures."""
from pathlib import Path

import pytest

from kristina_brain import MemoryInterpretation


@pytest.fixture
def cycle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import marcel_cycle

    return marcel_cycle


async def test_rehearsal_keeps_the_recorded_turn_separate_from_the_control_futures(cycle, tmp_path):
    data = await cycle.replay(tmp_path)
    initial, restored = data["pre_delivery"], data["restart"]
    assert initial["general"] == (("promise",),) and initial["local"] == (("truth",),)
    assert initial["ranking"] is None  # No evidence to rank both strategies.
    assert restored["proposal"] == initial["options"][1]
    assert restored["strategy"] == "return_choice" and restored["plan"] == ("truth",)
    assert restored["order"] == restored["decisive"] == (("honesty", "closeness"),)
    assert restored["basis"]["statements"] == (("reverse", "reply.local"),)
    assert restored["turns_added_by_retry"] == 0
    assert (restored["execution"], restored["response"]) == ("unexecuted", "unverified")
    control = data["synthetic_response"]
    assert control["prediction"] == initial["forecast"] and control["prediction"]
    assert control["signal"] == "partial" and control["recurring"] is None
    assert control["current"] == control["next_step"] == "listen"
    assert control["sources"][0] == data["promises"]["source"] == "reply.window"
    assert set(data["promises"]["initial"]) == {"explain", "visit"}
    # A fresh read of the actual transcript after all synthetic continuations.
    assert restored == await cycle.inspect_record(tmp_path / "scene.db", tmp_path / "receipt.json")


async def test_missing_source_or_changed_reply_cannot_be_reconstructed(cycle, tmp_path):
    path, receipt = tmp_path / "one.db", tmp_path / "host.json"
    await cycle.capture(path, receipt)
    decision, link, text, quotes = cycle.restore(receipt)
    brain = cycle.engine(path)
    brain.clock.advance(hours=96)
    await brain.start()
    try:
        before = await brain.store.get_dialogue_state(cycle.SCOPE)
        with pytest.raises(ValueError, match="conflicting replay"):
            await cycle.record_window(brain, decision, link, text + " Другой ответ.", quotes)
        assert before == await brain.store.get_dialogue_state(cycle.SCOPE)
        await brain.interpret_memory(cycle.SCOPE, interpretation=MemoryInterpretation(
            source_id=link.input_source_id, source_revision=decision.turn, zone="semantic",
            expected_version=1, interpretation_id="retract", meaning_id=None,
        ))
        assert not await link.is_recorded(brain, cycle.SCOPE, decision)
    finally:
        await brain.shutdown()
    with pytest.raises(ValueError, match="missing or invalid"):
        await cycle.inspect_record(path, receipt)
