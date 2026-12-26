"""Run the diagnostic CLI with real cascades, a generated portrait and an isolated database."""
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, patch

import test_face34 as portraits

from kristina_brain.autonomous import camera33, face34, people_cli
from kristina_brain.autonomous.face34 import extract
from kristina_brain.autonomous.people34 import SAMPLES, register, storage

cv2 = portraits.cv2


@skipUnless(cv2 is not None and hasattr(cv2, "CascadeClassifier"), "requires OpenCV 4.x")
class DiagnoseTests(TestCase):
    def test_diagnose_releases_camera_and_only_writes_anonymous_statistics(self):
        from kristina_brain.autonomous import diagnose34

        root = Path(self.enterContext(TemporaryDirectory()))
        runtime = root / "runtime"
        path = runtime / "people.db"
        sensor = runtime / "people-sensor.json"
        portrait = portraits.ExtractionTests.portrait()
        vector = extract(cv2, portrait, (42, 51, 168, 168))
        self.assertIsNotNone(vector)
        alias = "PrivateAlias"
        with storage(path) as db:
            uid = register(db, alias, [vector] * SAMPLES)
        sensor.write_bytes(b'{"previous":true}\n')
        before = path.read_bytes(), sensor.read_bytes()

        capture = self.enterContext(patch.object(cv2, "VideoCapture")).return_value
        capture.isOpened.return_value = True
        capture.getBackendName.return_value = "TEST"
        capture.get.return_value = 30.
        capture.read.return_value = True, portrait
        ticks = iter(range(1000))
        timer = SimpleNamespace(monotonic=lambda: next(ticks) / 30, sleep=lambda _: None)
        self.addCleanup(os.umask, os.umask(0o077))
        with (
            patch.object(sys, "argv", ["people.py", "--diagnose"]),
            patch.object(camera33, "time", timer),
            patch.object(diagnose34, "time", timer),
            patch.object(diagnose34, "STREAM_SECONDS", .1),
            patch.object(diagnose34, "FACE_SECONDS", .6),
            redirect_stdout(StringIO()) as output,
        ):
            people_cli.main(root)

        capture.release.assert_called_once()
        self.assertEqual((path.read_bytes(), sensor.read_bytes()), before)
        report = json.loads((runtime / "camera-check.json").read_text(encoding="utf-8"))
        for private in (alias, uid):
            self.assertNotIn(private.casefold(), (json.dumps(report) + output.getvalue()).casefold())
        self.assertGreater(report["stream"]["valid"], 0)
        self.assertIs(type(report["frames"]), int)
        self.assertGreater(report["frames"], 0)
        self.assertEqual(report["quality"]["single"], report["frames"])
        self.assertEqual(report["comparisons"]["matched"], report["frames"])
        self.assertEqual(sum(report["reasons"].values()), report["frames"])
        for field in ("quality", "reasons"):
            self.assertIsInstance(report[field], dict)
            for count in report[field].values():
                self.assertIs(type(count), int)
                self.assertGreaterEqual(count, 0)
        self.assert_anonymous(report)

    def test_stream_separates_read_failures_bad_shapes_and_repeated_frames(self):
        image = portraits.ExtractionTests.portrait()
        capture = self.enterContext(patch.object(cv2, "VideoCapture")).return_value
        capture.getBackendName.return_value = "TEST"
        capture.get.return_value = 30.
        capture.read.side_effect = [(True, image), (True, image.copy()), (False, None),
                                    OSError(), (True, image[:, :, 0]), (True, image[:200])]
        ticks = iter(range(10))
        timer = SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None)
        with patch.object(camera33, "time", timer), camera33.Camera() as cam:
            stream = cam.measure_stream(7.)
        self.assertEqual(stream["valid"], 3)
        self.assertEqual(stream["read_errors"], 2)
        self.assertEqual(stream["invalid"], 1)
        self.assertEqual(stream["repeated"], 1)
        self.assertEqual(stream["size_changes"], 1)
        capture.release.assert_called_once()

    def test_recheck_empty_frame_only_without_overriding_extra_or_shifted_faces(self):
        portrait = portraits.ExtractionTests.portrait()
        box = (42, 51, 168, 168)
        other = (2, 4, 45, 45)
        _, eyes = face34._cascades(cv2)
        verify = MagicMock()
        diagnostics = {}
        with patch.object(face34, "_cascades", return_value=(verify, eyes)):
            verify.detectMultiScale.side_effect = [[], [box]]
            self.assertIsNotNone(extract(cv2, portrait, box, diagnostics=diagnostics))
            self.assertEqual([c.kwargs["scaleFactor"] for c in verify.detectMultiScale.call_args_list], [1.08, 1.04])
            for detections, reason in (([other], "verify_offset"), ([box, other], "verify_multiple"),
                                       ([], "verify_empty")):
                for first_empty in (True, False):
                    if not detections and not first_empty:
                        continue
                    verify.reset_mock()
                    verify.detectMultiScale.side_effect = ([[]] if first_empty else []) + [detections]
                    self.assertIsNone(extract(cv2, portrait, box, diagnostics=diagnostics))
                    self.assertEqual(diagnostics["reason"], reason)
                    self.assertEqual(verify.detectMultiScale.call_count, 1 + int(first_empty))

    def assert_anonymous(self, data):
        for key, value in data.items():
            self.assertNotIn(key, {"name", "names", "vector", "vectors", "frame", "image", "images"})
            if isinstance(value, dict):
                self.assert_anonymous(value)
            else:
                self.assertNotIsInstance(value, list)
                if isinstance(value, str):
                    self.assertLess(len(value), 128)
