"""Check that stage 34 enrollment compatibility never reuses an earlier frame."""
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import test_face34 as portraits

from kristina_brain.autonomous import face34, people_cli
from kristina_brain.autonomous.mock import Region, Sample
from kristina_brain.autonomous.people34 import register, storage

cv = portraits.cv2


class CompatibilityTests(unittest.TestCase):
    def test_independent_matches_and_disagreement(self):
        a = [1., 0.] + [0.] * (face34.DIM - 2)
        b = [0., 1.] + [0.] * (face34.DIM - 2)
        enrolled = {"A": [a] * 6}
        self.assertEqual(face34.match(b, enrolled, native=a), ("A", "native_only"))
        self.assertEqual(face34.match(a, enrolled, native=a), ("A", "both"))
        self.assertEqual(face34.match(b, {**enrolled, "B": [b] * 6}, native=a), (None, "conflict"))
        # An independently accepted 0.925 competes even with a perfect 1.0.
        close = [.925, math.sqrt(1 - .925**2)] + a[2:]
        self.assertEqual(face34.match(b, {**enrolled, "B": [b] * 6}, native=close), (None, "conflict"))
        self.assertIsNone(face34.match(b, {"A": [a, b] * 3}, native=a)[0])
        self.assertIsNone(face34.match(b, {"A": [[0., 0., 1.] + a[3:]] * 6 + [a] * 6}, native=a)[0])

    @unittest.skipUnless(cv is not None and hasattr(cv, "CascadeClassifier"), "requires OpenCV")
    def test_current_frame_only_and_missing_eyes_block_both_paths(self):
        frame = portraits.ExtractionTests.portrait()
        box = (42, 51, 168, 168)
        native, diagnostics = [], {}
        vector = face34.extract(cv, frame, box, native=native, diagnostics=diagnostics)
        self.assertIsNotNone(vector)
        self.assertEqual(len(native), face34.DIM)
        self.assertEqual(diagnostics, {})
        verify, _ = face34._cascades(cv)
        with patch.object(face34, "_cascades", return_value=(verify, [])):
            self.assertIsNone(face34.extract(cv, frame, box, native=native, diagnostics=diagnostics))
        self.assertEqual(native, [])
        self.assertEqual(diagnostics, {"reason": "eyes_missing"})

    def test_one_bad_frame_is_silent_and_recovery_does_not_invent_a_visit(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        db = self.enterContext(storage(path))
        a = [1.] + [0.] * (face34.DIM - 1)
        b = [0., 1.] + a[2:]
        register(db, "А", [a] * 6)
        diagnostics, messages = {}, []
        frames = iter(["eyes_multiple"] + ["eyes_missing"] * 3 + ["ok"] * 4)

        def sample():
            reason = next(frames)
            camera.vector = b if reason == "ok" else None
            if camera.vector is None:
                diagnostics["reason"] = reason
            return Sample(Region.CENTER, "single")

        camera = SimpleNamespace(sample=sample)
        timer = SimpleNamespace(monotonic=iter(range(8)).__next__, sleep=lambda _: None)
        with patch.object(people_cli, "time", timer), patch.object(people_cli, "say", messages.append):
            with self.assertRaises(StopIteration):
                people_cli.watch(path, camera, db, 0, None, diagnostics, [])
        self.assertEqual(len(messages), 3)
        self.assertIn("не удалось найти оба глаза", messages[1])
        self.assertIn("Оба глаза найдены", messages[2])
        self.assertEqual(db.execute("SELECT count(*) FROM encounters").fetchone()[0], 0)
