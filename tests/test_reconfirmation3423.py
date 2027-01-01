"""A missing eye measurement cannot identify a person or move the follow-up."""
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from test_people34 import FACE, A, B

from kristina_brain.autonomous.continuity342 import Continuity
from kristina_brain.autonomous.people34 import SAMPLES, register, session, storage
from kristina_brain.clock import FixedClock

BOX = (100, 50, 160, 160)


class ReconfirmationTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.db = self.enterContext(storage(root / "people.db"))
        self.a = register(self.db, "А", [A] * SAMPLES)
        self.b = register(self.db, "Б", [B] * SAMPLES)
        self.signal = Mock(return_value="simulated")
        clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        self.visitor = self.enterContext(session(self.db, 0, clock=clock, signal=self.signal))
        self.stats = self.visitor.continuity.stats
        # Arrival at 0.6 s sets the follow-up at 4.6 s.
        for n in range(17):
            self.visitor.feed(FACE, n / 5, self.a, reason="original", box=BOX)
        for n in range(17, 20):
            self.visitor.feed(FACE, n / 5, None, reason="near", near_current=True, box=BOX)

    def first_then_missing(self, first=4., missing=4.3):
        self.visitor.feed(FACE, first, self.a, reason="original", box=BOX)
        self.visitor.feed(FACE, missing, None, reason="eyes_missing", box=BOX)
        self.assertEqual(self.stats["recovered"], 0)
        self.assertEqual(self.stats["assisted_checks"], 0)

    def check_visit(self, outcome, closure=None):
        rows = self.db.execute("SELECT person, outcome, closure FROM encounters")
        self.assertEqual([tuple(row) for row in rows], [(self.a, outcome, closure)])
        self.signal.assert_called_once()

    def test_fresh_match_at_both_deadlines_confirms_presence(self):
        self.first_then_missing()
        self.check_visit(None)
        self.visitor.feed(FACE, 4.6, self.a, reason="original", box=BOX)
        self.check_visit("visible")
        self.assertEqual(self.stats["recovered"], 1)
        self.assertEqual(self.stats["assisted_checks"], 1)
        self.assertEqual(self.stats["broken"], 0)

    def test_missing_measurement_does_not_restart_the_confirmation_clock(self):
        self.first_then_missing()
        self.visitor.feed(FACE, 4.601, self.a, reason="original", box=BOX)
        self.check_visit("unknown")
        self.assertEqual(self.stats["recovered"], 0)
        self.assertEqual(self.stats["broken"], 1)

    def test_two_missing_measurements_break_the_attempt_even_within_budget(self):
        self.first_then_missing(first=4.1, missing=4.25)
        self.visitor.feed(FACE, 4.4, None, reason="eyes_missing", box=BOX)
        self.visitor.feed(FACE, 4.6, self.a, reason="original", box=BOX)
        self.check_visit("unknown")
        self.assertEqual(self.stats["recovered"], 0)
        self.assertEqual(self.stats["broken"], 1)

    def test_recovery_after_the_follow_up_preserves_unknown(self):
        self.first_then_missing(first=4.2, missing=4.6)
        self.check_visit("unknown")
        self.visitor.feed(FACE, 4.75, self.a, reason="original", box=BOX)
        self.check_visit("unknown")
        self.assertEqual(self.stats["recovered"], 1)
        self.assertEqual(self.stats["assisted_checks"], 0)

    def test_another_profile_cannot_inherit_the_attempt(self):
        self.first_then_missing()
        for n in range(23, 30):
            self.visitor.feed(FACE, n / 5, self.b, reason="original", box=BOX)
        self.check_visit("unknown", "interrupted")
        self.assertTrue(self.visitor.blocked)
        self.assertEqual(self.stats["recovered"], 0)
        self.assertEqual(self.stats["broken"], 1)


class EyeWaitBoundaries(TestCase):
    def after_first(self, first_box=BOX):
        tracker = Continuity()
        tracker.update(0., "single", True, "original", BOX)
        tracker.update(.2, "single", False, "near", BOX, near_current=True)
        tracker.update(.4, "single", True, "original", first_box)
        return tracker

    def test_only_a_missing_eye_measurement_can_be_skipped(self):
        for code in ("near", "low", "eyes_conflict", "eyes_multiple", "verify_multiple", "blur"):
            with self.subTest(code=code):
                tracker = self.after_first()
                tracker.update(.6, "single", False, code, BOX, near_current=code == "near")
                tracker.update(.8, "single", True, "original", BOX)
                self.assertEqual(tracker.stats["eye_waits"], 0)
                self.assertEqual(tracker.stats["recovered"], 0)
                self.assertEqual(tracker.recent[-1]["outcome"], "confirmation_lost")

    def test_eye_miss_cannot_bridge_incompatible_boxes(self):
        left, right = (60, 50, 160, 160), (140, 50, 160, 160)
        for first, missing, final in ((left, BOX, right), (BOX, left, right), (left, right, BOX)):
            with self.subTest(first=first, missing=missing, final=final):
                tracker = self.after_first(first)
                tracker.update(.6, "single", False, "eyes_missing", missing)
                tracker.update(.8, "single", True, "original", final)
                self.assertEqual(tracker.recent[-1]["outcome"], "position")
                self.assertEqual(tracker.stats["recovered"], 0)

    def test_no_wait_can_start_when_the_budget_is_exhausted(self):
        tracker = self.after_first()
        tracker.update(1., "single", False, "eyes_missing", BOX)
        self.assertIsNone(tracker.pending)
        self.assertEqual(tracker.stats["eye_waits"], 0)
        self.assertEqual(tracker.stats["broken"], 1)
