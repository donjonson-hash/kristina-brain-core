"""Causal isolation and independent gates for the offline relationship probe."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.affect_shadow import Episode
from kristina_brain.relationship_history import Ratings, Sample
from kristina_brain.relationship_response import Model, Record, evaluate

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "roboparty_affect.py"))
NOW = DEMO["START"]
MODEL = Model(30, 30, 30, 0.25, 1)


def past(trust=9, bond=9, readiness=9):
    rows = []
    for day in range(1, 9):
        at = NOW - timedelta(days=day)
        event = Episode("demo", f"past-{day}", at, ())
        sample = Sample(event, "visitor", Ratings(trust, bond, readiness))
        rows.append(Record("observer", sample, at, topic="dream"))
    return rows


def probe(records, scenario="curiosity", topic="dream", available=True):
    frame = DEMO["scenarios"]()[scenario]
    return evaluate(frame, records, model=MODEL, topic=topic, available=available)


def test_history_cannot_override_general_pause_or_create_an_impulse():
    assert probe(past(), "overload").contact == "global_pause"
    assert probe(past(), "mixed").contact == "weak_impulse"
    assert probe(past(), "overload").private is None
    assert probe(past(), "mixed").private is None


def test_recipient_pause_requires_evidence_and_differs_from_uncertainty():
    positive, distant = probe(past()), probe(past(bond=1))
    assert positive.contact == "initiate"
    assert distant.contact == "recipient_pause"
    assert distant.private is None
    assert distant.outreach.high < positive.outreach.low
    for sparse in ([], past(bond=None)):
        unknown = probe(sparse)
        assert unknown.contact == "uncertain"
        assert unknown.outreach is None and unknown.private is None


@pytest.mark.parametrize("axis", ["trust", "readiness"])
def test_private_dimension_does_not_constrain_public_contact(axis):
    high, low, missing = (probe(past(**{axis: score})) for score in (9, 1, None))
    assert high.contact == low.contact == missing.contact == "initiate"
    assert high.outreach == low.outreach == missing.outreach
    assert missing.private is None
    assert 0 <= low.private.low <= low.private.value < high.private.value <= high.private.high <= 1


def test_private_evidence_requires_the_right_topic_and_material():
    known = probe(past())
    assert known.private is not None
    for other in (probe(past(), topic="letter"), probe(past(), available=False), probe(past(), available=None)):
        assert other.outreach == known.outreach
        assert other.private is None


def test_late_records_and_current_or_future_events_never_enter_the_forecast():
    rows = past()
    bad = past(trust=1, bond=1, readiness=1)[0]
    extra = []
    for i, (age, delay) in enumerate(((1, 0), (1, 1), (0, 0), (-1, 1))):
        event = Episode("demo", f"unseen-{i}", NOW - timedelta(hours=age), ())
        extra.append(replace(bad, sample=replace(bad.sample, episode=event), recorded_at=NOW + timedelta(hours=delay)))
    assert probe(iter(extra + rows)) == probe(rows)


def test_one_event_once_and_no_target_leakage():
    rows = past()
    assert probe(reversed(rows + rows)) == probe(rows)
    row = rows[0]
    changed = replace(row.sample, ratings=Ratings(1, 1, 1))
    with pytest.raises(ValueError):
        probe([*rows, replace(row, sample=changed)])
    forged = replace(row.sample.episode, event_id="explore")
    with pytest.raises(ValueError):
        probe([replace(row, sample=replace(row.sample, episode=forged))])


def test_binding_checked_even_without_directed_reactions_or_a_choice():
    row = past()[0]
    unrelated = replace(row.sample.episode, scope="another")
    for wrong in (
        replace(row, observer="other"),
        replace(row, sample=replace(row.sample, recipient="other")),
        replace(row, sample=replace(row.sample, episode=unrelated)),
    ):
        with pytest.raises(ValueError):
            probe([wrong])


def test_same_last_rating_different_past_and_no_feedback_from_choices():
    rows = past()
    close = probe(rows)
    guarded = probe([rows[0], *past(readiness=2)[1:]])
    distant = probe([rows[0], *past(bond=2)[1:]])
    assert close.outreach == guarded.outreach
    assert guarded.private.high < close.private.low
    assert distant.contact == "recipient_pause"
    relabelled = [replace(r, sample=replace(r.sample, decision="withhold")) for r in rows]
    assert probe(relabelled) == close


def test_each_half_life_discounted_separately_and_time_only_widens_bounds():
    frame = DEMO["scenarios"]()["curiosity"]
    # At ages 1 and 3 days with a two-day half-life the older weight is exactly half.
    latest, older = past(trust=9, bond=9, readiness=9)[0], past(trust=0, bond=0, readiness=0)[2]
    model = Model(2, 1, 0.5, 0.25, 1)
    assert evaluate(frame, [latest, older], model=model).history.readiness.value is None
    result = evaluate(frame, [latest, older], model=model, topic="dream")
    assert result.history.trust.value == pytest.approx(6)
    assert result.history.bond.value == pytest.approx(7.2)
    assert result.history.readiness.value == pytest.approx(144 / 17)
    rows = past()
    close = probe(rows)
    gap = timedelta(days=180)
    old = []
    for row in rows:
        dated = replace(row.sample.episode, at=row.sample.episode.at - gap)
        old.append(replace(row, sample=replace(row.sample, episode=dated), recorded_at=dated.at))
    stale = probe(old)
    assert stale.history.trust.value == pytest.approx(close.history.trust.value)
    assert stale.history.trust.weight == pytest.approx(close.history.trust.weight / 64)
    assert stale.outreach.low < close.outreach.low <= close.outreach.high < stale.outreach.high
    assert stale.contact == "uncertain" and stale.private is None


def test_model_controls_and_missing_material_are_distinct_from_zero():
    frame = DEMO["scenarios"]()["curiosity"]
    control = evaluate(frame, past(bond=0), model=replace(MODEL, bond_gain=0))
    assert control.contact == "initiate"
    assert control.outreach.low == control.outreach.high == frame.with_stimulus.desires["ask"]
    assert probe(past(readiness=0)).private.value == 0
    assert probe(past(readiness=None)).private is None
    with pytest.raises(ValueError):
        replace(MODEL, reserve=0)
    with pytest.raises(ValueError):
        replace(MODEL, bond_gain=float("nan"))
    with pytest.raises(ValueError):
        replace(past()[0], recorded_at=NOW - timedelta(days=2))


def test_demo_reproduces_the_paired_experiment_and_sensitivity_grid():
    path = Path(__file__).resolve().parents[1] / "examples" / "relationship_replay.py"
    report = runpy.run_path(str(path))["experiment"]()
    rows = report["same_frame"]
    assert report["global_pause_control"] == "global_pause"
    assert report["no_history_effect_control"] == "initiate"
    assert rows["close"]["sensitivity"] == {"initiate": 24, "uncertain": 3}
    assert rows["distant"]["sensitivity"] == {"recipient_pause": 23, "uncertain": 4}
    assert rows["latest_only"]["contact"] == rows["long_gap"]["contact"] == "uncertain"
    assert rows["close"]["private"]["value"] == pytest.approx(0.366525)
    assert rows["reserved"]["private"]["value"] == pytest.approx(0.1200316593)
    assert rows["reserved"]["private"] == pytest.approx(rows["low_trust"]["private"])
    assert rows["reserved"]["history"]["trust"] != rows["low_trust"]["history"]["trust"]
