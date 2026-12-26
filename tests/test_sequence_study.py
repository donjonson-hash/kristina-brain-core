"""Equal confirmation counts can yield different choices only on new, checkable reports."""
import pytest

from kristina_brain.autonomous.experiment32 import experiment


async def test_order_changes_the_sixth_choice_without_changing_counts_or_replaying_the_fourth():
    cases = {row["case"]: row for row in await experiment()}
    late, early = (cases[key]["sixth"] for key in ("late_miss", "early_miss"))
    for label, recent in (("late_miss", 0.484375), ("early_miss", 0.953125)):
        branch = cases[label]
        before = branch["sixth"]["before"]
        assert (before["confirmed"], before["absent"]) == (4, 1)
        assert before["probability"] == pytest.approx(5 / 7)
        assert before["recent"] == pytest.approx(recent)
        assert before == branch["history"][-1]["after"]
        for prefix in ("", "free_", "reread_"):
            probe = cases[prefix + label]["sixth"]
            assert probe["before"] == before
            assert sum(step["reading"] for step in probe["trace"]) == 1
        replay = cases["reread_" + label]["sixth"]
        assert replay["after"] == before
        assert all(t["status"] == "idle" and not t["debited"] for t in replay["trace"])
        free = cases["free_" + label]["sixth"]
        assert free["trace"][2]["readiness"] != branch["sixth"]["trace"][2]["readiness"]
        assert free["trace"][-1]["status"] == "declined" and free["after"] == before

    assert late["before"]["effective"] < early["before"]["effective"]
    a, b = late["trace"][2], early["trace"][2]
    for key in ("previous", "reported", "document", "readiness", "cost", "reserve"):
        assert a[key] == b[key]
    assert a["gain"] > a["cost"] > b["gain"]
    assert a["status"] == "planned" and b["status"] == "declined"
    assert not any(step["debited"] for step in early["trace"])
    assert early["before"] == early["after"]
    assert sum(step["debited"] > 0 for step in late["trace"]) == 1
    assert late["trace"][-1]["status"] == "confirmed"
    assert late["after"]["confirmed"] == 5 and late["after"]["absent"] == 1
    assert late["after"]["effective"] > late["before"]["effective"]


def test_stage_31_receipts_rebuild_recent_history_but_do_not_accept_corrupt_priors():
    from datetime import UTC, datetime

    from kristina_brain.autonomous.reliability import Ledger

    now = datetime(2026, 1, 3, tzinfo=UTC)
    ledger = Ledger()
    # Old checks contain only cumulative counts, including a plan crossing the update.
    for day, found in ((1, True), (2, False)):
        prior = (dict(confirmed=0, absent=0, probability=0.5) if day == 1
                 else dict(confirmed=1, absent=0, probability=0.66666667))
        start = f"2026-01-0{day}T12:0"
        read, plan, end = (start + f"{m}:00+00:00" for m in (1, 2, 3))
        ids = dict(source_id="a", message_id=f"day-{day}")
        receipt = dict(place="shelf", seen=["letter"] if found else [], before=0.4, after=0.365, at=end, **ids)
        check = dict(subject="letter", document="letter", previous="drawer", reported="shelf",
                     read_at=read, planned_at=plan, at=end, spent=0.035, receipt=receipt,
                     status="confirmed" if found else "absent", trust=dict(prior, after=0.66666667 if found else 0.5))
        fact = dict(subject="letter", current="shelf", status="new")
        reading = dict(prior=prior, facts=[fact], replayed=False, **ids)
        assert ledger.record(dict(subject="letter", at=read, reading=reading, verification=check), now)
    snapshot = ledger.score("a")
    assert snapshot["recent"] == 0.375 and snapshot["effective"] == 0.4375
    stale = dict(snapshot, recent=0.75)
    assert not ledger.record(dict(reading=dict(source_id="a", prior=stale, trust_version=32)), now)
    assert ledger.score("a") == snapshot
