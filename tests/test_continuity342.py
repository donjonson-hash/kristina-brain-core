"""Check encounter continuity at a 5 Hz sampling rate without opening a camera."""
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from test_people34 import EMPTY, FACE, A, B

from kristina_brain.autonomous.mock import Sample
from kristina_brain.autonomous.people34 import SAMPLES, register, session, storage
from kristina_brain.clock import FixedClock

BOX = (240, 100, 160, 160)
MOVED = (20, 100, 160, 160)


class ContinuityTests(TestCase):
    @contextmanager
    def scene(self):
        clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        self.signal = Mock(return_value="simulated")
        with TemporaryDirectory() as root, storage(Path(root) / "people.db") as db:
            self.db = db
            self.a = register(db, "А", [A] * SAMPLES)
            self.b = register(db, "Б", [B] * SAMPLES)
            with session(db, 0, clock=clock, signal=self.signal) as visitor:
                yield visitor

    def rows(self):
        return [tuple(row) for row in self.db.execute(
            "SELECT person, outcome, closure FROM encounters ORDER BY id"
        )]

    def begin(self, visitor):
        for n in range(22):
            visitor.feed(FACE, n / 5, self.a, reason="original", box=BOX)
        self.assertEqual(self.rows(), [(self.a, None, None)])
        self.signal.assert_called_once()

    def test_missing_eyes_before_deadline_requires_fresh_match_at_deadline(self):
        with self.scene() as visitor:
            self.begin(visitor)
            visitor.feed(FACE, 22 / 5, None, reason="eyes_missing", box=BOX)
            self.assertEqual(self.rows(), [(self.a, None, None)])
            visitor.feed(FACE, 23 / 5, self.a, reason="original", box=BOX)
            self.assertEqual(self.rows(), [(self.a, "visible", None)])
            self.signal.assert_called_once()

    def test_missing_eyes_at_deadline_is_unknown_even_if_next_frame_matches(self):
        with self.scene() as visitor:
            self.begin(visitor)
            visitor.feed(FACE, 22 / 5, self.a, reason="original", box=BOX)
            visitor.feed(FACE, 23 / 5, None, reason="eyes_missing", box=BOX)
            self.assertEqual(self.rows(), [(self.a, "unknown", None)])
            visitor.feed(FACE, 24 / 5, self.a, reason="original", box=BOX)
            self.assertEqual(self.rows(), [(self.a, "unknown", None)])
            self.signal.assert_called_once()

    def test_identity_uncertainty_or_displacement_breaks_continuity(self):
        for sample, reason, box in (
            (FACE, "low", BOX),
            (FACE, "conflict", BOX),
            (FACE, "verify_multiple", BOX),
            (Sample(quality="ambiguous"), None, None),
            (FACE, "eyes_missing", MOVED),
        ):
            with self.subTest(quality=sample.quality, reason=reason, box=box), self.scene() as visitor:
                self.begin(visitor)
                visitor.feed(sample, 22 / 5, None, reason=reason, box=box)
                visitor.feed(FACE, 23 / 5, self.a, reason="original", box=BOX)
                self.assertEqual(self.rows(), [(self.a, "unknown", None)])
                self.signal.assert_called_once()

    def test_handover_after_miss_requires_three_seconds_without_a_face(self):
        with self.scene() as visitor:
            self.begin(visitor)
            visitor.feed(FACE, 22 / 5, None, reason="eyes_missing", box=BOX)
            for n in range(23, 30):
                visitor.feed(FACE, n / 5, self.b, reason="original", box=BOX)
            self.assertEqual(self.rows(), [(self.a, "unknown", "interrupted")])
            for n in range(30, 45):  # 2.8 seconds from first to last empty frame.
                visitor.feed(EMPTY, n / 5, None)
            for n in range(45, 50):
                visitor.feed(FACE, n / 5, self.b, reason="original", box=BOX)
            self.assertEqual(self.rows(), [(self.a, "unknown", "interrupted")])
            self.signal.assert_called_once()
            for n in range(50, 66):  # Exactly 3 seconds.
                visitor.feed(EMPTY, n / 5, None)
            for n in range(66, 70):
                visitor.feed(FACE, n / 5, self.b, reason="original", box=BOX)
            self.assertEqual(self.rows(), [(self.a, "unknown", "interrupted"), (self.b, None, None)])
            self.assertEqual(self.signal.call_count, 2)

    def test_technical_misses_cannot_establish_an_initial_identity(self):
        with self.scene() as visitor:
            for n in range(24):
                if n % 4 == 3:
                    visitor.feed(FACE, n / 5, None, reason="eyes_missing", box=BOX)
                else:
                    visitor.feed(FACE, n / 5, self.a, reason="original", box=BOX)
            self.assertEqual(self.rows(), [])
            self.signal.assert_not_called()

    def test_limits_apply_from_the_last_match_not_the_last_miss(self):
        for missed, expected in (([4.2, 4.4], "visible"), ([4., 4.2, 4.4], "unknown"),
                                 ([3.9, 4.2], "unknown")):
            with self.subTest(missed=missed), self.scene() as visitor:
                # The final case has two misses but the last match was at 3.6.
                end = 19 if missed[0] == 3.9 else round(missed[0] * 5)
                for n in range(end):
                    visitor.feed(FACE, n / 5, self.a, box=BOX)
                for t in missed:
                    visitor.feed(FACE, t, None, reason="blur", box=BOX)
                visitor.feed(FACE, 4.6, self.a, box=BOX)
                self.assertEqual(self.rows(), [(self.a, expected, None)])
                self.assertEqual(visitor.continuity.stats["assisted_checks"], int(expected == "visible"))

    def test_empty_frame_is_not_a_departure_and_recovery_requires_the_same_area(self):
        for next_box, expected in ((BOX, "visible"), (MOVED, "unknown")):
            with self.subTest(box=next_box), self.scene() as visitor:
                self.begin(visitor)
                visitor.feed(EMPTY, 4.4)
                visitor.feed(FACE, 4.6, self.a, box=next_box)
                self.assertEqual(self.rows(), [(self.a, expected, None)])
                self.signal.assert_called_once()
                for n in range(24, 40):
                    visitor.feed(EMPTY, n / 5)
                self.assertEqual(self.rows(), [(self.a, expected, "not_detected")])
                self.assertFalse(visitor.continuity.matches)
                self.assertIsNone(visitor.continuity.box)
