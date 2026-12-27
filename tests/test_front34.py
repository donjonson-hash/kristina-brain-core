"""Front calibration must confirm each new sample against the original profile."""
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_calibration341 import FACE, pose

from kristina_brain.autonomous import calibrate341
from kristina_brain.autonomous.face34 import match
from kristina_brain.autonomous.mock import Sample
from kristina_brain.autonomous.people34 import (
    SAMPLES,
    profiles,
    register,
    session,
    storage,
)
from kristina_brain.clock import FixedClock


class FrontCalibrationTests(TestCase):
    def setUp(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        self.db = self.enterContext(storage(path))
        self.a = register(self.db, "А", [pose(0)] * SAMPLES)
        register(self.db, "Б", [pose(90)] * SAMPLES)
        self.initial = profiles(self.db)
        clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        with session(self.db, 0, signal=lambda _: "simulated", clock=clock) as visitor:
            for n in range(30):
                visitor.feed(FACE, n / 5, self.a)
        self.history = self.encounters()
        self.assertTrue(self.history)

    def encounters(self):
        return list(self.db.execute("SELECT * FROM encounters ORDER BY id"))

    def calibrate(self, *, first_only=False, interruption=None):
        native = []
        camera = SimpleNamespace(vector=None)
        self.frames = 0

        def sample():
            self.frames += 1
            if not first_only or self.frames == 1:
                native[:] = pose(0)
            camera.vector = pose(32)
            if self.frames == 5:
                if interruption == "conflict":
                    camera.vector = pose(90)
                elif interruption == "ambiguous":
                    return Sample(quality="ambiguous")
            return FACE

        camera.sample = sample
        ticks = iter(range(1000))

        def monotonic():
            self.elapsed = next(ticks) / 5
            return self.elapsed

        timer = SimpleNamespace(monotonic=monotonic, sleep=lambda _: None)
        with patch.object(calibrate341, "time", timer):
            calibrate341.calibrate(camera, self.db, "А", str, native=native, front=True)

    def test_front_adds_one_confirmed_view_and_keeps_anchors_and_history(self):
        self.assertIsNone(match(pose(32), self.initial)[0])
        self.calibrate()
        self.assertEqual(self.frames, 6)
        known = profiles(self.db)
        self.assertEqual(known, {**self.initial, self.a: self.initial[self.a] + [pose(32)] * SAMPLES})
        self.assertEqual(match(pose(32), known), (self.a, "additional"))
        self.assertEqual(self.encounters(), self.history)

    def test_first_confirmation_cannot_be_reused_for_later_frames(self):
        with self.assertRaises(ValueError):
            self.calibrate(first_only=True)
        self.assertGreaterEqual(self.elapsed, 60)
        self.assertEqual(profiles(self.db), self.initial)
        self.assertEqual(self.encounters(), self.history)

    def test_conflicting_identities_or_multiple_faces_abort_incomplete_series(self):
        for interruption in ("conflict", "ambiguous"):
            with self.subTest(interruption=interruption):
                with self.assertRaises(ValueError):
                    self.calibrate(interruption=interruption)
                self.assertEqual(self.frames, 5)
                self.assertEqual(profiles(self.db), self.initial)
                self.assertEqual(self.encounters(), self.history)
