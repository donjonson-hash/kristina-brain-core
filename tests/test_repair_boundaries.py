"""Recipient boundaries, private choice and history must vary independently."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.repair_boundaries import View, replay
from kristina_brain.self_inquiry import Tick

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "repair_boundaries.py"))
day, source, propose = DEMO["day"], DEMO["source"], DEMO["propose"]
boundary, accept, answer = DEMO["boundary"], DEMO["accept"], DEMO["answer"]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def row():
    return await DEMO["experiment"]()


@pytest.fixture
def view(row):
    p = propose(source(row))
    return View(p, boundary(p, "allow"), accept(p))


def check(timeline, view, *answers):
    return replay(timeline, view.proposal, contacts=(view.contact,) if view.contact else (),
                  assistance=(view.assistance,) if view.assistance else (), answers=answers)


def test_refusal_neither_creates_restraint_nor_cancels_the_wish(row, view):
    t = source(row)
    denied = replace(view, contact=boundary(view.proposal, "decline"))
    silent = check(t, denied)
    willing = check(t, denied, answer(denied, "proceed"))
    restraint = check(t, denied, answer(denied, "refrain"))
    assert silent.current is None and not silent.history
    assert willing.current.answer.choice == "proceed"
    assert restraint.current.answer.choice == "refrain"
    for report in (silent, willing, restraint):
        assert report.active and report.view.permission == "declined" and not report.compatible
        assert report.view.proposal.intention == t.current
        assert t.current.full.selected.net == pytest.approx(0.12)
        assert t.current.forecast.memory.approval is True


def test_permission_cannot_choose_for_the_author(row, view):
    t = source(row)
    assert not check(t, view).compatible
    no = check(t, view, answer(view, "refrain"))
    yes = check(t, view, answer(view, "proceed"))
    assert no.current.answer.choice == "refrain" and not no.compatible
    assert yes.compatible and yes.current.tick.at == day(93)
    assert no.view == yes.view and no.view.permission == "allowed"


def test_neither_permission_implies_the_other_even_after_time_passes(row, view):
    for partial in (replace(view, contact=None), replace(view, assistance=None), View(view.proposal, None, None)):
        report = check(source(row, 200), partial, answer(partial, "proceed"))
        assert report.view.permission == "unknown" and not report.compatible
    no = replace(view, assistance=replace(view.assistance, stance="decline"))
    assert not check(source(row), no, answer(no, "proceed")).compatible


def test_consent_does_not_extend_to_new_content_channel_or_parties(row, view):
    p = view.proposal
    changed = replace(view, contact=replace(view.contact, channel="other-inbox"))
    assert changed.permission == "other_channel"
    assert not check(source(row), changed, answer(changed, "proceed")).compatible
    for altered in (replace(p, content="private-reasons"), replace(p, channel="via-friend")):
        with pytest.raises(ValueError):
            replay(source(row), altered, assistance=(view.assistance,))
    for pair in (replace(p.parties, recipient="friend"), replace(p.parties, sender="proxy"),
                 replace(p.parties, synthetic=False), replace(p.parties, scope="elsewhere")):
        foreign = replace(view.contact, parties=pair, author=pair.recipient)
        with pytest.raises(ValueError):
            replay(source(row), p, contacts=(foreign,))


def test_no_author_can_supply_the_other_side_of_the_decision(view):
    parties = view.proposal.parties
    for statement in (view.contact, view.assistance):
        with pytest.raises(ValueError):
            replace(statement, author=parties.sender)
    with pytest.raises(ValueError):
        replace(answer(view, "refrain"), author=parties.recipient)


@pytest.mark.parametrize("trigger", ["cue", "prompt", None])
def test_external_trigger_cannot_be_relabelled_by_later_silence(row, view, trigger):
    for ticks in ((), (Tick(day(93), trigger), Tick(day(98), "free"))):
        report = check(source(row, ticks=ticks), view, answer(view, "refrain"))
        assert report.active and report.current is None and not report.history
    for free in (False, None):
        assert check(source(row), view, replace(answer(view, "refrain"), voluntary=free)).current is None


def test_withdrawal_then_renewal_cannot_revive_old_choice(row, view):
    first = answer(view, "proceed")
    stop = replace(view.assistance, version=2, basis="stop", at=day(94), known_at=day(95), stance="withdraw")
    again = replace(view.assistance, version=3, basis="again", at=day(96), known_at=day(96))
    fresh = replace(first, view=replace(view, assistance=again), version=2, basis="fresh", at=day(97), known_at=day(97))

    def read(cut):
        return replay(source(row, cut), view.proposal, contacts=(view.contact,),
                      assistance=(again, stop, view.assistance, stop), answers=(fresh, first, first))

    before, withdrawn, renewed, pending, after = map(read, (95, 96, 97, 98, 99))
    assert before.compatible
    assert withdrawn.view.permission == "withdrawn" and withdrawn.current is None
    assert renewed.view.permission == "allowed" and not renewed.compatible
    assert pending.current is None
    assert withdrawn.history == renewed.history == pending.history == (before.current,)
    assert after.compatible and after.current.answer == fresh and after.history == (before.current, after.current)


def test_contact_veto_between_answer_and_tick_suppresses_use_without_claiming_restraint(row, view):
    stop = replace(view.contact, version=2, basis="distance", at=day(92), known_at=day(92),
                   stance="decline", channel=None)
    report = replay(source(row), view.proposal, contacts=(view.contact, stop), assistance=(view.assistance,),
                    answers=(answer(view, "proceed"),))
    assert report.view.permission == "declined" and not report.history and report.current is None
    with pytest.raises(ValueError):
        check(source(row), replace(view, contact=None), answer(view, "proceed"))


def test_personal_revision_has_its_own_opportunity(row, view):
    first = answer(view, "proceed")
    second = replace(first, version=2, basis="rethink", at=day(94), known_at=day(94), choice="refrain")
    pending = check(source(row, 95), view, second, first)
    final = check(source(row), view, first, second)
    assert pending.current is None and not pending.compatible and pending.history[0].answer == first
    assert final.current.answer == second and not final.compatible and len(final.history) == 2


def test_new_forecast_invalidates_even_before_a_new_intention_exists(row, view):
    later = replace(row, basis="updated-forecast", version=2, at=day(94), known_at=day(94))
    reply = answer(view, "proceed")
    for cut in (95, 99):
        t = source(row, cut, later=(later,))
        old = check(t, view, reply)
        assert not old.active and old.current is None and not old.compatible
        assert old.history[0].answer == reply
        if cut == 95:
            assert t.current is None
        else:
            assert t.current.full.selected == view.proposal.intention.full.selected
            with pytest.raises(ValueError, match="superseded"):
                replay(t, replace(view.proposal, basis="new", at=day(95), known_at=day(95)))
    with pytest.raises(ValueError):
        check(source(row, wins=4), view, reply)
    with pytest.raises(ValueError):
        propose(source(row, wins=4))


def test_no_recycled_grounds_conflicting_versions_or_forged_chronology(row, view):
    t = source(row)
    reply = answer(view, "refrain")
    for key in (row.basis, row.memory.result.basis, row.impact.basis, view.proposal.basis,
                view.contact.basis, view.assistance.basis, "repair-ground-0"):
        with pytest.raises(ValueError):
            check(t, view, replace(reply, basis=key))
    with pytest.raises(ValueError):
        check(t, view, reply, replace(reply, choice="proceed"))
    with pytest.raises(ValueError):
        check(t, view, replace(reply, version=2))
    with pytest.raises(ValueError):
        replace(reply, at=view.assistance.known_at)
    with pytest.raises(ValueError):
        check(source(row, 89), view, reply)
