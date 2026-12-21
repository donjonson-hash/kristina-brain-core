"""Check journal provenance, authority boundaries and the difference between intent and access."""
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from kristina_brain.expectations import ExpectationConflict
from kristina_brain.private_expression import Intent
from kristina_brain.private_revisit import NoteKey, RevisitLog

NOTE = NoteKey("tenant", "story", "writer", "page1")
WRITE = Intent("story", "e1", "yes", "no")
START = datetime(2026, 1, 1, tzinfo=UTC)
LATER = START + timedelta(days=90)


@pytest.fixture
def journal(tmp_path):
    with closing(RevisitLog(tmp_path / "journal.db")) as log:
        assert log.saved(NOTE, WRITE, START, "saved1")
        yield log


def test_original_and_prior_appraisals_survive_reopening_and_retries(tmp_path):
    path = tmp_path / "journal.db"
    with closing(RevisitLog(path)) as log:
        log.saved(NOTE, WRITE, START, "saved1")
        log.select(NOTE, "s1", LATER, saved="e1", trigger="free")
        log.access(NOTE, "a1", LATER, selection="s1", receipt="read1")
        log.assess(NOTE, "v1", LATER, opened="a1", appraisal="keep")
        first = log.history(NOTE)
        assert [e.event_id for e in first] == ["e1", "s1", "a1", "v1"]
    with closing(RevisitLog(path)) as log:
        local = LATER.astimezone(timezone(timedelta(hours=5, minutes=30)))
        assert not log.saved(NOTE, WRITE, START, "saved1")
        assert not log.select(NOTE, "s1", local, saved="e1", trigger="free")
        assert not log.access(NOTE, "a1", local, selection="s1", receipt="read1")
        assert not log.assess(NOTE, "v1", local, opened="a1", appraisal="keep")
        now = local + timedelta(days=1)
        log.select(NOTE, "s2", now, saved="e1", trigger="prompt")
        log.access(NOTE, "a2", now, selection="s2", receipt="read2")
        log.assess(NOTE, "v2", now, opened="a2", appraisal="revise")
        rows = log.history(NOTE)
        assert rows[:4] == first
        assert [e.code for e in rows if e.stage == "assessed"] == ["keep", "revise"]
        assert [e.parent for e in rows[4:]] == ["e1", "s2", "a2"]
        assert rows[-1].at.tzinfo == UTC and rows[-1].at == now


def test_selection_without_receipt_and_failed_access_cannot_support_appraisal(journal):
    journal.select(NOTE, "s", LATER, saved="e1", trigger="cue")
    assert journal.history(NOTE)[-1].stage == "selected"
    with pytest.raises(ExpectationConflict):
        journal.assess(NOTE, "v", LATER, opened="s", appraisal="keep")
    journal.access(NOTE, "miss", LATER, selection="s", receipt=None)
    assert not journal.access(NOTE, "miss", LATER, selection="s", receipt=None)
    with pytest.raises(ExpectationConflict):
        journal.assess(NOTE, "v", LATER, opened="miss", appraisal="unclear")
    with pytest.raises(ExpectationConflict):
        journal.access(NOTE, "late", LATER, selection="s", receipt="read2")
    assert [e.stage for e in journal.history(NOTE)] == ["saved", "selected", "unavailable"]


def test_parent_cannot_cross_any_part_of_the_note_key(journal):
    journal.select(NOTE, "s", LATER, saved="e1", trigger="free")
    for field in ("tenant", "scope", "owner", "source"):
        other = replace(NOTE, **{field: "elsewhere"})
        assert journal.history(other) == ()
        with pytest.raises(ExpectationConflict):
            journal.access(other, "a", LATER, selection="s", receipt="read1")
    for field in ("tenant", "scope"):
        other = replace(NOTE, **{field: "elsewhere"})
        assert journal.saved(other, replace(WRITE, scope=other.scope), START, "saved1")
        assert len(journal.history(other)) == 1
    assert len(journal.history(NOTE)) == 2


def test_no_overwriting_sources_triggers_receipts_or_appraisals(journal):
    with pytest.raises(ExpectationConflict):
        journal.saved(NOTE, replace(WRITE, event_id="e2"), LATER, "saved2")
    journal.select(NOTE, "s1", LATER, saved="e1", trigger="prompt")
    with pytest.raises(ExpectationConflict):
        journal.select(NOTE, "s1", LATER, saved="e1", trigger="free")
    journal.access(NOTE, "a1", LATER, selection="s1", receipt="read1")
    journal.assess(NOTE, "v1", LATER, opened="a1", appraisal="qualify")
    for event in ("v1", "v2"):
        with pytest.raises(ExpectationConflict):
            journal.assess(NOTE, event, LATER, opened="a1", appraisal="revise")
    journal.select(NOTE, "s2", LATER, saved="e1", trigger="cue")
    with pytest.raises(ExpectationConflict):
        journal.access(NOTE, "a2", LATER, selection="s2", receipt="read1")
    assert journal.access(NOTE, "a2", LATER, selection="s2", receipt="read2")
    assert [e.code for e in journal.history(NOTE) if e.stage == "assessed"] == ["qualify"]


def test_no_backdating_missing_intent_or_note_text_as_a_receipt(journal):
    page = replace(NOTE, source="page2")
    intent = replace(WRITE, event_id="e2")
    for invalid in (replace(intent, scope="other"), replace(intent, express="no"),
                    replace(intent, express=None), replace(intent, express="later")):
        with pytest.raises(ValueError):
            journal.saved(page, invalid, START, "saved2")
    with pytest.raises(ValueError):
        journal.saved(page, intent, START, "words from my private note")
    with pytest.raises(ValueError):
        journal.select(NOTE, "s", LATER.replace(tzinfo=None), saved="e1", trigger="free")
    with pytest.raises(ExpectationConflict):
        journal.select(NOTE, "s", START - timedelta(microseconds=1), saved="e1", trigger="free")
    journal.select(NOTE, "s", LATER, saved="e1", trigger="free")
    with pytest.raises(ExpectationConflict):
        journal.access(NOTE, "a", START, selection="s", receipt="read1")
    assert journal.history(page) == () and len(journal.history(NOTE)) == 2
