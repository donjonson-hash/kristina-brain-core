"""A private promise can change a forecast without proving an act, a motive or a breach."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.self_responsibility import audit, compare

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_responsibility.py"))
day, hour, observe = DEMO["day"], DEMO["hour"], DEMO["observe"]
situation, recall, change = DEMO["situation"], DEMO["recall"], DEMO["change"]
acknowledge = DEMO["acknowledge"]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def frames():
    async with DEMO["experiment"]() as frames:
        return frames


def resolve(pair, fact, account=None):
    return audit(pair, at=day(80), observations=(fact,), account=account)


def test_real_decline_and_removing_only_the_promise_term_agree(frames):
    control, pledged = frames
    local = situation(pledged)
    a = compare(control, local)
    b = compare(pledged, local, recall=recall(pledged))
    assert control.review == pledged.review and control.promise is None
    assert a.effective == a.baseline == b.baseline
    assert a.effective.choice(local.prospect) == "continue"
    assert b.effective.choice(local.prospect) == "pause"
    assert (a.effective.first, a.effective.second) == pytest.approx((0.1, -0.3))
    assert (b.effective.first, b.effective.second) == pytest.approx((-0.2, 0.4))
    assert resolve(a, observe(control, work=False)).outcome == "no_promise"


def test_stronger_competing_reason_and_exact_tie_do_not_force_compliance(frames):
    _, frame = frames
    local = situation(frame)
    for second, expected in ((-0.5, "continue"), (-0.3, None), (-0.1, "pause")):
        pair = compare(frame, replace(local, first_value=0.9, second_value=second), recall=recall(frame))
        assert pair.baseline.choice(local.prospect) == "continue"
        assert pair.effective.choice(local.prospect) == expected
    already = compare(frame, replace(local, first_value=0), recall=recall(frame))
    assert already.baseline.choice(local.prospect) == already.effective.choice(local.prospect) == "pause"


def test_unexpected_action_and_late_account_are_separate_from_prediction(frames):
    _, frame = frames
    pair = compare(frame, situation(frame), recall=recall(frame))
    work = observe(frame, work=True)
    account = acknowledge(frame, work)
    assert pair.effective.choice(pair.situation.prospect) == "pause"
    assert audit(pair, at=day(80)).outcome == "pending"
    assert audit(pair, at=work.known_at, observations=[work], account=account).fact is None
    before = audit(pair, at=account.known_at, observations=[work], account=account)
    assert before.outcome == "unmet" and before.account is None
    after = audit(pair, at=day(80), observations=[work, work], account=account)
    assert after.outcome == "deliberate_breach" and after.fact == before.fact
    assert resolve(pair, work, replace(account, intentional=False)).outcome == "unmet"
    assert resolve(pair, observe(frame, work=False)).outcome == "kept"


def test_no_recall_is_not_proof_of_forgetting_or_of_a_deliberate_breach(frames):
    _, frame = frames
    local = situation(frame)
    unknown = compare(frame, local)
    forgotten = compare(frame, local, recall=replace(recall(frame), aware=False))
    assert unknown.effective is None and forgotten.effective == forgotten.baseline
    work = observe(frame, work=True)
    for pair in (unknown, forgotten):
        assert resolve(pair, work, acknowledge(frame, work)).outcome == "unmet"
        assert resolve(pair, observe(frame, work=False)).outcome == "matched"


def test_impossibility_needs_specific_evidence_of_unavailability(frames):
    _, frame = frames
    work = observe(frame, work=True)
    forced = replace(work, case=replace(work.case, free=False))
    for available, expected in (("first_only", "impossible"), ("unknown", "unknown"), ("both", "constrained")):
        local = replace(situation(frame), availability=available)
        pair = compare(frame, local, recall=recall(frame))
        assert resolve(pair, forced).outcome == expected
        if available == "first_only":
            assert pair.effective is None and pair.baseline is None
            with pytest.raises(ValueError):
                resolve(pair, work)
    unclear = replace(work, case=replace(work.case, free=None))
    assert resolve(pair, unclear).outcome == "unknown"


def test_revision_is_conditional_and_preserves_the_original(frames):
    _, frame = frames
    local = situation(frame)
    amendment = change(frame, "except_deadline")
    revised = compare(frame, local, changes=[amendment, amendment], recall=recall(frame, 2))
    assert revised.version == 2 and revised.frame.promise == frame.promise
    assert revised.effective == revised.baseline and revised.state == "exception"
    assert resolve(revised, observe(frame, work=True)).outcome == "exception"
    normal = compare(frame, replace(local, deadline=False), changes=[amendment], recall=recall(frame, 2))
    assert normal.state == "revised" and normal.effective.choice(local.prospect) == "pause"
    assert resolve(normal, observe(frame, work=False)).outcome == "kept"
    uncertain = compare(frame, replace(local, deadline=None), changes=[amendment], recall=recall(frame, 2))
    assert uncertain.effective is None and resolve(uncertain, observe(frame, work=True)).outcome == "unknown"
    with pytest.raises(ValueError):
        compare(frame, local, changes=[amendment], recall=recall(frame))


def test_release_is_terminal_and_an_eventual_match_is_not_fulfilment(frames):
    _, frame = frames
    local = situation(frame)
    release = change(frame, "release")
    pair = compare(frame, local, changes=[release])
    assert pair.state == "released" and pair.effective == pair.baseline
    assert resolve(pair, observe(frame, work=False)).outcome == "released"
    second = hour(local.prospect, 8)
    revised = change(frame, "except_deadline")
    final = replace(release, version=3, at=second, known_at=second)
    both = compare(frame, local, changes=[final, revised])
    assert both.changes == (revised, final) and both.state == "released"
    with pytest.raises(ValueError):
        compare(frame, local, changes=[release, replace(revised, version=3, at=second, known_at=second)])


def test_no_backdating_after_a_delayed_confirmation(frames):
    _, frame = frames
    local = situation(frame)
    late = replace(change(frame, "release"), known_at=frame.at)
    pair = compare(frame, local, changes=[late], recall=recall(frame))
    assert pair.state == "active" and not pair.changes
    work = observe(frame, work=True)
    act = work.case.act
    prior_act = replace(act, event=replace(act.event, at=frame.at))
    with pytest.raises(ValueError):
        resolve(pair, replace(work, case=replace(work.case, act=prior_act)))
    with pytest.raises(ValueError):
        compare(frame, replace(local, known_at=frame.at))
    with pytest.raises(ValueError):
        replace(acknowledge(frame, work), at=work.known_at)


def test_authority_versions_and_distinct_grounds(frames):
    _, frame = frames
    local = situation(frame)
    amendment = change(frame, "except_deadline")
    for item in (amendment, recall(frame), acknowledge(frame, observe(frame, work=True))):
        with pytest.raises(ValueError):
            replace(item, author=local.prospect.scene.recipient)
    with pytest.raises(ValueError):
        replace(amendment, voluntary=False)
    for forged in (replace(amendment, version=3), replace(amendment, basis=local.basis),
                   replace(amendment, basis=frame.promise.basis),
                   replace(amendment, promise=replace(frame.promise, event="other"))):
        with pytest.raises(ValueError):
            compare(frame, local, changes=[forged])
    with pytest.raises(ValueError):
        compare(frame, local, changes=[amendment, change(frame, "release")])
    with pytest.raises(ValueError):
        compare(frame, local, recall=replace(recall(frame), basis=frame.review.terms.basis))


def test_foreign_and_conflicting_observations_cannot_settle_a_promise(frames):
    _, frame = frames
    local = situation(frame)
    pair = compare(frame, local, recall=recall(frame))
    work, rest = observe(frame, work=True), observe(frame, work=False)
    with pytest.raises(ValueError):
        audit(pair, at=day(80), observations=[work, rest])
    with pytest.raises(ValueError):
        resolve(pair, rest, acknowledge(frame, work))
    with pytest.raises(ValueError):
        resolve(pair, work, replace(acknowledge(frame, work), basis=pair.recall.basis))
    for forged in (replace(work.case, context="other"), replace(work.case, actual=work.case.other),
                   replace(work.case, act=replace(work.case.act, recipient="other"))):
        with pytest.raises(ValueError):
            resolve(pair, replace(work, case=forged))


@pytest.mark.parametrize("trigger", ["prompt", "cue", None])
def test_waiting_cannot_make_a_prompted_release_voluntary(frames, trigger):
    _, frame = frames
    local = situation(frame)
    clock = tuple(replace(tick, trigger=trigger) if tick.at == hour(local.prospect, 7) else tick
                  for tick in frame.ticks)
    with pytest.raises(ValueError):
        compare(replace(frame, ticks=clock), local, changes=[change(frame, "release")])
