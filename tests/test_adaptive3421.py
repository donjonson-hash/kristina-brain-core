"""A moving face with weak evidence may resume only a previously confirmed encounter."""
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from test_people34 import FACE, A, B

from kristina_brain.autonomous.people34 import SAMPLES, register, session, storage
from kristina_brain.clock import FixedClock


def box(n):
    return (120 + 4 * n, 100, 160, 160)


class AdaptiveTests(TestCase):
    @contextmanager
    def scene(self):
        clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        self.signal = Mock(return_value="simulated")
        with TemporaryDirectory() as root, storage(Path(root) / "people.db") as db:
            self.db = db
            self.a = register(db, "А", [A] * SAMPLES)
            self.b = register(db, "Б", [B] * SAMPLES)
            with session(db, 0, clock=clock, signal=self.signal) as visitor:
                for n in range(17):
                    visitor.feed(FACE, n / 5, self.a, reason="original", box=box(n))
                self.check_encounter(None)
                yield visitor

    def check_encounter(self, outcome, closure=None):
        rows = self.db.execute("SELECT person, outcome, closure FROM encounters ORDER BY id")
        self.assertEqual([tuple(row) for row in rows], [(self.a, outcome, closure)])
        self.signal.assert_called_once()

    def near_series(self, visitor, *, interruption=None):
        for n in range(17, 22):
            reason = "conflict" if n == 19 and interruption == "conflict" else "near"
            rect = (460, 100, 160, 160) if n == 19 and interruption == "jump" else box(n)
            visitor.feed(FACE, n / 5, None, reason=reason, box=rect,
                         near_current=reason == "near" and interruption != "unattributed")

    def test_two_fresh_matches_restore_the_same_moving_face_only_once(self):
        with self.scene() as visitor:
            self.near_series(visitor)
            stats = visitor.continuity.stats
            self.assertEqual(stats["gaps"], 1)
            visitor.feed(FACE, 22 / 5, self.a, reason="original", box=box(22))
            self.check_encounter(None)
            self.assertEqual(stats["recovered"], 0)
            visitor.feed(FACE, 23 / 5, self.a, reason="original", box=box(23))
            self.check_encounter("visible")
            self.assertEqual(stats["recovered"], 1)
            self.assertEqual(stats["assisted_checks"], 1)
            self.assertEqual(stats["broken"], 0)

    def test_unattributed_near_conflict_or_jump_cannot_bridge_the_gap(self):
        for interruption in ("unattributed", "conflict", "jump"):
            with self.subTest(interruption=interruption), self.scene() as visitor:
                self.near_series(visitor, interruption=interruption)
                for n in (22, 23):
                    visitor.feed(FACE, n / 5, self.a, reason="original", box=box(n))
                self.check_encounter("unknown")
                self.assertEqual(visitor.continuity.stats["recovered"], 0)
                self.assertEqual(visitor.continuity.stats["assisted_checks"], 0)

    def test_first_match_at_deadline_is_too_late_for_two_confirmations(self):
        with self.scene() as visitor:
            visitor.feed(FACE, 17 / 5, self.a, reason="original", box=box(17))
            for n in range(18, 23):
                visitor.feed(FACE, n / 5, None, reason="near", box=box(n), near_current=True)
            visitor.feed(FACE, 23 / 5, self.a, reason="original", box=box(23))
            self.check_encounter("unknown")
            self.assertEqual(visitor.continuity.stats["recovered"], 0)
            self.assertEqual(visitor.continuity.stats["assisted_checks"], 0)

    def test_unconfirmed_deadline_cannot_be_repaired_by_a_late_match(self):
        with self.scene() as visitor:
            self.near_series(visitor)
            visitor.feed(FACE, 22 / 5, self.a, reason="original", box=box(22))
            visitor.feed(FACE, 23 / 5, None, reason="eyes_missing", box=box(23))
            self.check_encounter("unknown")
            self.assertEqual(visitor.continuity.stats["recovered"], 0)
            visitor.feed(FACE, 24 / 5, self.a, reason="original", box=box(24))
            self.check_encounter("unknown")

    def test_other_profile_interrupts_pending_recovery(self):
        with self.scene() as visitor:
            self.near_series(visitor)
            visitor.feed(FACE, 22 / 5, self.a, reason="original", box=box(22))
            for n in range(23, 29):
                visitor.feed(FACE, n / 5, self.b, reason="original", box=box(n))
            self.check_encounter("unknown", "interrupted")
            self.assertEqual(visitor.continuity.stats["recovered"], 0)

    def test_input_pause_over_one_second_invalidates_pending_recovery(self):
        with self.scene() as visitor:
            # The next match at 4.4 is within the normal 1.3 s recovery window
            # from 3.2, but the camera supplied no frames for 1.1 seconds.
            visitor.feed(FACE, 3.3, None, reason="near", box=box(17), near_current=True)
            for n in (22, 23):
                visitor.feed(FACE, n / 5, self.a, reason="original", box=box(n))
            self.check_encounter("unknown")
            self.assertEqual(visitor.continuity.stats["broken"], 1)
            self.assertEqual(visitor.continuity.stats["recovered"], 0)
            self.assertEqual(visitor.continuity.stats["assisted_checks"], 0)

    def test_single_technical_miss_still_needs_only_one_fresh_match(self):
        with self.scene() as visitor:
            for n in range(17, 22):
                visitor.feed(FACE, n / 5, self.a, reason="original", box=box(n))
            visitor.feed(FACE, 22 / 5, None, reason="eyes_missing", box=box(22))
            visitor.feed(FACE, 23 / 5, self.a, reason="original", box=box(23))
            self.check_encounter("visible")
            self.assertEqual(visitor.continuity.stats["recovered"], 1)
            self.assertEqual(visitor.continuity.stats["assisted_checks"], 1)
