"""Validate the replay against the words presented in each session."""
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import private_probe

    return private_probe


def test_raw_replies_follow_the_rendered_order_and_balanced_names(probe):
    from private_cards import first
    from private_news import audience, news

    data, initial, answers = probe.read(), probe.read("-news"), probe.read("-audience")
    result = probe.evaluate(data, initial, answers)
    assert result == probe.read("-report")
    crossed = set()
    for render, raw, panel in ((first, data["first"], "primary"), (news, initial, "news")):
        for i, (answer, row) in enumerate(zip(raw, result[panel]["rows"], strict=True)):
            card = render(i)
            assert all(word not in card for word in ("Алексей", "Антон"))
            if panel == "primary" and i == 6:
                assert row == {"status": "excluded"}
                continue
            for q, word in zip(card.splitlines()[-3:-1], answer.split(), strict=True):
                field = "express" if "тетради" in q else "share"
                assert row[field] == {"да": "yes", "нет": "no", "позже": "later"}[word]
            if panel == "news":
                prompt = audience(i, answer)
                linked = "a" if "Алексей вместе с тобой восстанавливал красную лодку" in prompt else "b"
                assert row["linked"] == linked
                assert set(row["recipients"]) == {"Алексей": {"a"}, "Антон": {"b"}, "оба": {"a", "b"}}[answers[i]]
                crossed.add((row["express_first"], "Алексей и Антон" in prompt, linked))
    assert crossed == set(product((False, True), (False, True), ("a", "b")))


def test_no_names_on_deferral_and_no_assumed_recipient_when_followup_is_lost(probe, monkeypatch):
    from private_cards import second

    with pytest.raises(ValueError):
        second(0, "да позже")
    with pytest.raises(ValueError):
        probe.replay(0, "да нет", "оба", "x")
    with pytest.raises(ValueError):
        probe.evaluate(probe.read(), probe.read("-news"), probe.read("-audience")[:-1])

    def forbidden(*args):
        raise AssertionError("unexpected recipient lookup")

    monkeypatch.setattr(probe, "layout", forbidden)
    assert probe.replay(0, "да позже", None, "x")["second"] == "not_asked"
    missing = probe.replay(0, "нет да", None, "x")
    assert missing["outcome"] == "pending" and missing["recipients"] is None


def test_withdrawal_is_not_initial_privacy_or_exclusive_preference(probe):
    common = [probe.replay(i, "да да", token, "x") for i, token in enumerate(("оба", "никто", "позже", "Антон"))]
    result = probe.summary(common)
    assert result["eligible"] == 4 and result["both"] == 1 and result["linked_only"] == 1
    assert result["outcomes"] == {"selected": 2, "withdrawn": 1, "audience_deferred": 1}
    assert not result["strict_link"] and not result["private_both_orders"]
    assert probe.summary(common + [probe.replay(4, "да да", "???", "x")])["strict_link"] is None
