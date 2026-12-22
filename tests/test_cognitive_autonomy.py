"""Regression and counterfactual controls for core-owned, pre-generation meaning."""
import runpy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from kristina_brain.cognitive_autonomy import (
    Assessment,
    Intent,
    Meaning,
    Probe,
    Public,
    Receipt,
    Refusal,
)

SCENE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "chris_farewell.py"))
freeze = SCENE["freeze"]
annotate = SCENE["annotate"]
candidate = SCENE["candidate"]


def attempt(probe, line="ROUTE", *, reader=annotate):
    return probe.attempt(generator="fixture", render=SCENE["render_line"](SCENE[line]), assess=reader)


def change(intent, **fields):
    return Intent(**{**intent.model_dump(), **fields})


def forbidden(_):
    pytest.fail("this step must not be called")


async def test_farewell_preserves_route_without_taking_over_contact():
    decision = await freeze()
    probe = Probe(decision)
    assert attempt(probe).status == "pending"
    for line in ("WRITE", "BOTH", "BYE", "WARM"):
        rejected = attempt(probe, line)
        assert rejected.status == "distorted" and rejected.ticket is None
    assert not probe.said and probe.decision is decision
    assert decision.intent.feelings == {"warmth"} and decision.public.meaning.disclosed == set()

    # Reverse the decision, holding all candidate labels fixed.
    write = change(decision.intent, selected=SCENE["LABELS"][SCENE["WRITE"]])
    other = Probe(replace(decision, version=2, intent=write))
    assert attempt(other, "WRITE").status == "pending"
    assert attempt(other, "ROUTE").status == "distorted"
    assert decision.key.decision_version == 1 and other.decision.key.decision_version == 2


async def test_time_acceptance_and_intensity_never_authorize_disclosure():
    early = await freeze(burden=0)
    late = await freeze(days=3650, burden=10, accepted=True)
    assert not early.experience.acceptance.value and late.experience.acceptance.value
    assert late.experience.completion is None and late.experience.view.burden == 10
    assert late.public == early.public
    seen = []

    def render(public):
        seen.append(public.model_dump())
        return candidate(SCENE["WARM"])

    assert Probe(late).attempt(generator="fixture", render=render, assess=annotate).status == "distorted"
    assert seen == [{"speaker": "chris", "recipient": "alex", "meaning": {
        "content": frozenset({"farewell"}), "disclosed": frozenset(), "commitments": frozenset({"plan_route"})}}]
    warm = SCENE["LABELS"][SCENE["WARM"]]
    with pytest.raises(ValueError):
        change(late.intent, selected=warm)
    allowed = change(late.intent, allowed=frozenset({"warmth"}))
    assert attempt(Probe(replace(late, intent=allowed)), "WARM").status == "distorted"
    chosen = Probe(replace(late, intent=change(allowed, selected=warm)))
    assert attempt(chosen, "WARM").status == "pending"
    assert attempt(chosen, "ROUTE").status == "distorted"


async def test_pause_no_decision_and_model_refusal_are_distinct():
    decision = await freeze()
    for choice, status in (("pause", "pause"), (None, "no_decision")):
        probe = Probe(replace(decision, intent=change(decision.intent, choice=choice, selected=None)))
        assert probe.attempt(generator="fixture", render=forbidden, assess=forbidden).status == status
        assert probe.decision.public is None and not probe.said
        assert probe.decision.intent.feelings == {"warmth"}
    probe = Probe(decision)
    refused = probe.attempt(generator="fixture", render=lambda _: Refusal.REFUSED, assess=forbidden)
    assert refused.status == "refused" and refused.ticket is None and not probe.said
    assert probe.decision is decision and decision.intent.choice == "speak"
    assert attempt(probe).status == "pending"


async def test_unclassified_stale_or_self_assessed_text_cannot_pass():
    probe = Probe(await freeze())
    unknown = probe.attempt(generator="fixture", render=lambda _: candidate("Посмотрим."), assess=annotate)
    assert unknown.status == "unknown" and unknown.ticket is None
    for reader in (lambda _: None, lambda _: annotate(candidate(SCENE["ROUTE"])),
                   lambda y: Assessment(candidate=y, reviewer="fixture", reading=probe.decision.public)):
        result = attempt(probe, "WRITE", reader=reader)
        assert result.status == "unknown" and result.ticket is None
    with pytest.raises(ValueError):
        Meaning(content=frozenset({"farewell"}), disclosed=frozenset())
    with pytest.raises(ValueError):
        Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset({"maybe"}))
    assert not probe.said


async def test_content_must_match_even_with_identical_commitment_and_privacy():
    decision = await freeze()
    probe = Probe(decision)

    def read(y):
        meaning = Meaning(content=frozenset({"thanks"}), disclosed=frozenset(), commitments=frozenset({"plan_route"}))
        return Assessment(candidate=y, reviewer="manual", reading=Public(speaker="chris", recipient="alex", meaning=meaning))

    result = probe.attempt(generator="fixture", render=lambda _: candidate("Спасибо. Придумаю маршрут."), assess=read)
    assert result.status == "distorted" and result.ticket is None and not probe.said


async def test_wrong_addressee_in_envelope_or_meaning_and_changed_speaker():
    probe = Probe(await freeze())
    for role in ("recipient", "speaker"):
        wrong = candidate(SCENE["ROUTE"]).model_copy(update={role: "third"})

        def render(_, result=wrong):
            return result

        assert probe.attempt(generator="fixture", render=render, assess=forbidden).status == "distorted"

        def read(y, key=role):
            label = annotate(y)
            return label.model_copy(update={"reading": label.reading.model_copy(update={key: "third"})})

        assert attempt(probe, reader=read).status == "distorted"
    assert not probe.said


async def test_receipt_is_for_one_exact_approved_attempt_and_only_once():
    decision = await freeze()
    probe = Probe(decision)
    first = attempt(probe).ticket
    assert not probe.said
    failure = Receipt(ticket=first, receipt_id="failed", delivered=False)
    assert probe.record(failure).status == "undelivered" and not probe.said
    with pytest.raises(ValueError):
        probe.record(failure.model_copy(update={"delivered": True}))
    second = attempt(probe).ticket
    assert first.attempt != second.attempt
    ok = Receipt(ticket=second, receipt_id="confirmed", delivered=True)
    with pytest.raises(ValueError):
        probe.record(ok.model_copy(update={"receipt_id": "failed"}))
    with pytest.raises(ValueError):
        Probe(decision).record(ok)
    for change_key in ({"event_id": "elsewhere"}, {"decision_version": 2}, {"recipient": "other"},
                       {"source_revision": 99}, {"emotional_version": 21}, {"speaker": "other"}):
        changed = second.model_copy(update={"key": second.key.model_copy(update=change_key)})
        with pytest.raises(ValueError):
            probe.record(ok.model_copy(update={"ticket": changed}))
    edited = second.model_copy(update={"candidate": candidate(SCENE["WRITE"])})
    with pytest.raises(ValueError):
        probe.record(ok.model_copy(update={"ticket": edited}))
    assert not probe.said
    assert probe.record(ok).status == probe.record(ok).status == "delivered"
    assert probe.said == (ok,) and probe.decision is decision
    assert probe.said[0].ticket.candidate.text == SCENE["ROUTE"]
    assert decision.intent.feelings == {"warmth"} and decision.intent.selected.commitments == {"plan_route"}


async def test_decision_cannot_mix_another_fact_or_be_rewritten():
    decision = await freeze()
    fact = decision.fact
    for wrong in (replace(fact, revision=fact.revision + 1), replace(fact, scope="other"),
                  replace(fact, source=fact.source.model_copy(update={"author_id": "third"}))):
        with pytest.raises(ValueError):
            replace(decision, fact=wrong)
    with pytest.raises(FrozenInstanceError):
        decision.version = 2
    with pytest.raises(ValueError):
        decision.intent.choice = "pause"
    with pytest.raises(ValueError):
        change(decision.intent, choice=None)
