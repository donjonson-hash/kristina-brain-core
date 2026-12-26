"""An explicit name and fresh, consistent frames must precede a guided profile update."""
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_calibration341 import FACE, pose

from kristina_brain.autonomous import guided34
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


class GuidedTests(TestCase):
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

    def guide(self, *, answer="А", after="same"):
        native = []
        camera = SimpleNamespace(vector=None)
        self.before = self.after = 0
        self.asked = False

        def ask(prompt):
            self.assertFalse(self.asked)
            self.assertEqual(profiles(self.db), self.initial)
            self.assertEqual(self.encounters(), self.history)
            self.asked = True
            return answer

        def sample():
            angle = 35
            if self.asked:
                self.after += 1
                if after in ("ambiguous", "unavailable"):
                    camera.vector = None
                    native.clear()
                    return Sample(quality=after)
                if after == "Б":
                    angle = 90
                elif after == "different" or (after == "queued" and self.after > 3):
                    angle = -35
            else:
                self.before += 1
            camera.vector = pose(angle)
            native[:] = pose(angle)
            return FACE

        camera.sample = sample
        ticks = iter(range(1000))
        timer = SimpleNamespace(monotonic=lambda: next(ticks) / 5, sleep=lambda _: None)
        with patch.object(guided34, "time", timer):
            guided34.guided(camera, self.db, "А", str, native=native, ask=ask)

    def test_correct_name_and_fresh_series_add_one_view_without_changing_history(self):
        self.assertIsNone(match(pose(35), self.initial, native=pose(35))[0])
        self.guide()
        self.assertGreaterEqual(self.before, SAMPLES)
        self.assertGreaterEqual(self.after, 3)
        known = profiles(self.db)
        self.assertEqual(known, {**self.initial, self.a: self.initial[self.a] + [pose(35)] * SAMPLES})
        self.assertEqual(match(pose(35), known), (self.a, "additional"))
        self.assertEqual(self.encounters(), self.history)

    def test_blank_or_wrong_name_cannot_authorize_an_update(self):
        for answer in ("", "Б", "A"):  # Latin A is distinct from Cyrillic А.
            with self.subTest(answer=answer):
                with self.assertRaises(ValueError):
                    self.guide(answer=answer)
                self.assertTrue(self.asked)
                self.assertEqual(profiles(self.db), self.initial)
                self.assertEqual(self.encounters(), self.history)

    def test_name_alone_cannot_override_changed_face_or_lost_signal(self):
        for after in ("Б", "different", "queued", "ambiguous", "unavailable"):
            with self.subTest(after=after):
                with self.assertRaises((ValueError, RuntimeError)):
                    self.guide(after=after)
                self.assertGreater(self.after, 0)
                self.assertEqual(profiles(self.db), self.initial)
                self.assertEqual(self.encounters(), self.history)
