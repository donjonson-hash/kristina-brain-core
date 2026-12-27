from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import test_face34 as portraits

from kristina_brain.autonomous.camera33 import Camera
from kristina_brain.autonomous.face34 import extract, identify
from kristina_brain.autonomous.people34 import profiles, session, storage
from kristina_brain.autonomous.people_cli import enroll
from kristina_brain.clock import FixedClock

cv2 = portraits.cv2


@skipUnless(cv2 is not None and hasattr(cv2, "CascadeClassifier"), "requires OpenCV 4.x")
class CameraIntegration(TestCase):
    def test_two_enrollments_and_reopen_with_real_cascades_and_no_camera(self):
        pictures = [portraits.ExtractionTests.portrait(), portraits.ExtractionTests.portrait(34, 25, 17, 40, -70)]
        times = iter(range(500))
        timer = SimpleNamespace(monotonic=lambda: next(times) / 5, sleep=lambda _: None)
        path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        capture = self.enterContext(patch.object(cv2, "VideoCapture")).return_value
        with Camera(describe=extract) as camera:
            with storage(path) as db, patch("kristina_brain.autonomous.people_cli.time", timer), redirect_stdout(StringIO()):
                for name, image in zip(("А", "Б"), pictures, strict=True):
                    capture.read.return_value = True, image
                    enroll(camera, db, name)
                self.assertEqual(db.execute("SELECT count(*) FROM encounters").fetchone()[0], 0)
            with storage(path) as db:
                enrolled = profiles(db)
                for i, image in enumerate(pictures):
                    capture.read.return_value = True, cv2.convertScaleAbs(image, alpha=.95, beta=7)
                    clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
                    with session(db, i, clock=clock, signal=lambda _: "simulated") as v:
                        events = []
                        for n in range(6):
                            sample = camera.sample()
                            events.extend(v.feed(sample, n / 5, identify(camera.vector, enrolled)))
                        self.assertEqual(events[0]["name"], ("А", "Б")[i])
                        self.assertEqual(events[0]["previous"], 0)
                capture.read.return_value = False, None
                self.assertEqual(camera.sample().quality, "unavailable")
                self.assertIsNone(camera.vector)
        capture.release.assert_called_once()
