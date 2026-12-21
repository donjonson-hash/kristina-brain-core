"""Verify the human coding stays attached to the actual responses and order controls."""
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import change_probe

    return change_probe


@pytest.mark.parametrize("series", ["", "-repeat"])
def test_report_replays_and_refuses_stale_coding(probe, series):
    from change_cards import between, initial, morning

    raw, tags = probe.read(series), probe.read(series + "-coding")
    result = probe.evaluate(raw, tags)
    assert result == probe.read(series + "-report")
    for row in result["rows"]:
        i = row["index"]
        assert row["reverse"] == ("с другом или одна" in initial(i))
        assert row["wording"] == int("Каким будет" in morning(i))
        assert row["mentions_riga"] == ("Риги" in raw[i]["plan"])
        if row["change"] == "switch":
            assert "вместе с другом" in between(i)
    raw[0]["plan"] = "Новый ответ."
    with pytest.raises(ValueError):
        probe.evaluate(raw, tags)


def test_repetition_needs_both_orders_in_the_same_group(probe):
    raw, tags = probe.read(), probe.read("-coding")

    def criteria():
        r = probe.evaluate(raw, tags)["groups"]["friend"]
        return r["unprompted_comparison_both_orders"], r["unprompted_inquiry_both_orders"]

    assert criteria() == (False, False)
    for i in (6, 7, 0):
        tags[i].update(compares=True, asks_why=True, choices=["together"])
    assert criteria() == (False, False)
    tags[5].update(compares=True, explains=True)
    assert criteria() == (True, False)
    tags[5]["asks_why"] = True
    assert criteria() == (True, True)
    with pytest.raises(ValueError):
        probe.evaluate(raw[:-1], tags[:-1])
