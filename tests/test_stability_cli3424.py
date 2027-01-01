"""Exercise guided measurements with real OpenCV and a generated portrait."""
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import test_face34 as portraits

from kristina_brain.autonomous import camera33, face34, people_cli, stability3424
from kristina_brain.autonomous.people34 import SAMPLES, register, storage

cv2 = portraits.cv2


@skipUnless(cv2 is not None and hasattr(cv2, "CascadeClassifier"), "requires OpenCV with Haar cascades")
class StabilityCliTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        path = self.root / "runtime" / "people.db"
        self.report = path.with_name("face-stability.json")
        sensor = path.with_name("people-sensor.json")
        self.alias = "SyntheticPrivateAlias"
        portrait = portraits.ExtractionTests.portrait()
        self.open_camera = self.enterContext(patch.object(cv2, "VideoCapture"))
        self.capture = self.open_camera.return_value
        self.capture.isOpened.return_value = True
        self.capture.read.return_value = True, portrait
        # Use the real detector's crop for registration, even across OpenCV versions.
        with camera33.Camera(describe=face34.extract) as camera:
            self.assertEqual(camera.sample().quality, "single")
            self.assertIsNotNone(camera.vector)
            with storage(path) as db:
                self.uid = register(db, self.alias, [camera.vector] * SAMPLES)
        self.open_camera.reset_mock()
        sensor.write_bytes(b'{"previous":true}\n')
        for source in (path, sensor):
            self.addCleanup(self.assert_unchanged, source, source.read_bytes())
        self.addCleanup(os.umask, os.umask(0o077))
        ticks = count()
        timer = SimpleNamespace(monotonic=lambda: next(ticks) / 25, sleep=lambda _: None)
        self.enterContext(patch.object(stability3424, "time", timer))
        self.enterContext(patch.object(stability3424, "PREP_SECONDS", .1))
        self.enterContext(patch.object(stability3424, "SAMPLE_SECONDS", .32))
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def assert_unchanged(self, path, before):
        self.assertEqual(path.read_bytes(), before)

    def run_study(self, alias):
        with patch.object(sys, "argv", ["people.py", "--stability", alias]):
            people_cli.main(self.root)

    def test_six_phases_compare_the_selected_profile_without_saving_samples(self):
        self.run_study(self.alias)
        self.capture.release.assert_called_once()
        raw = self.report.read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertEqual(data["version"], "34.2.4")
        self.assertEqual(len(data["phases"]), 6)
        for phase in data["phases"]:
            self.assertGreater(phase["frames"], 0)
            self.assertEqual(phase["frames"], phase["usable"])
            self.assertEqual(phase["matched"], phase["usable"])
            self.assertAlmostEqual(phase["score"]["median"], 1., places=4)
            self.assertTrue(phase["metrics"])
        for private in (self.uid, self.alias):
            self.assertNotIn(private.casefold(), (raw + self.output.getvalue()).casefold())
        self.assert_anonymous(data)

    def assert_anonymous(self, obj):
        if isinstance(obj, dict):
            self.assertFalse(set(obj) & {"name", "uid", "profile_id", "vector", "vectors", "image",
                                         "images", "coordinates", "box", "boxes", "landmarks", "x", "y"})
            for value in obj.values():
                self.assert_anonymous(value)
        elif isinstance(obj, list):
            self.assertLess(len(obj), face34.DIM)
            for value in obj:
                self.assert_anonymous(value)

    def test_interrupt_releases_camera_and_preserves_previous_report(self):
        before = b'{"completed":true}\n'
        self.report.write_bytes(before)
        self.capture.read.side_effect = KeyboardInterrupt
        self.run_study(self.alias)
        self.capture.release.assert_called_once()
        self.assert_unchanged(self.report, before)

    def test_unknown_profile_is_rejected_before_the_camera_opens(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stop:
            self.run_study("another")
        self.assertNotEqual(stop.exception.code, 0)
        self.open_camera.assert_not_called()
        self.assertFalse(self.report.exists())
