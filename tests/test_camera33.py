"""Exercise the local camera boundary with no camera or OpenCV installation."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from kristina_brain.autonomous.camera33 import Camera
from kristina_brain.autonomous.mock import Region, Sample


class CameraTest(TestCase):
    def setUp(self):
        self.cv = MagicMock(error=RuntimeError)
        self.cv.data.haarcascades = "/test"
        self.capture = self.cv.VideoCapture.return_value
        self.capture.isOpened.return_value = True
        detector = self.cv.CascadeClassifier.return_value
        self.verifier = MagicMock()
        self.verifier.empty.return_value = False
        self.cv.CascadeClassifier.side_effect = lambda path: self.verifier if "alt2" in path else detector
        detector.empty.return_value = False
        self.detect = detector.detectMultiScale
        self.frame = SimpleNamespace(shape=(480, 640, 3), dtype=SimpleNamespace(name="uint8"))
        self.capture.read.return_value = (True, self.frame)
        gray = self.cv.cvtColor.return_value
        gray.shape = (480, 640)
        gray.mean.return_value = 80
        gray.std.return_value = 20
        self.loader = self.enterContext(patch("kristina_brain.autonomous.camera33.import_module", return_value=self.cv))
        self.enterContext(patch("kristina_brain.autonomous.camera33.Path.is_file", return_value=True))

    def test_no_file_or_network_inputs_and_no_capture_when_dependencies_missing(self):
        for bad in (False, -1, 2**31, 0.1, "0", "video.mp4", "https://example.org"):
            with self.assertRaises(ValueError):
                Camera(bad)
        cam = Camera()
        self.loader.assert_not_called()
        self.loader.side_effect = ImportError
        with self.assertRaisesRegex(RuntimeError, "OpenCV"), cam:
            self.fail("unexpected capture")
        self.loader.side_effect = None
        self.cv.CascadeClassifier.return_value.empty.return_value = True
        with self.assertRaisesRegex(RuntimeError, "каскад"), cam:
            self.fail("unexpected capture")
        del self.cv.CascadeClassifier  # OpenCV 5.x wheels omit the Haar detector.
        with self.assertRaisesRegex(RuntimeError, "CascadeClassifier.*<5"), cam:
            self.fail("unexpected capture")
        self.cv.VideoCapture.assert_not_called()

    def test_unavailable_device_and_exception_both_release_handle(self):
        self.capture.isOpened.return_value = False
        with self.assertRaisesRegex(RuntimeError, "недоступна"), Camera(2):
            self.fail("unexpected capture")
        self.capture.release.assert_called_once()
        self.capture.isOpened.return_value = True
        with self.assertRaisesRegex(ValueError, "stop"), Camera(2) as cam:
            raise ValueError("stop")
        self.assertEqual(self.capture.release.call_count, 2)
        with self.assertRaises(RuntimeError):
            cam.sample()

    def test_signal_loss_dark_and_malformed_frames_never_report_absence(self):
        self.capture.read.side_effect = [
            (False, None), OSError(), (True, SimpleNamespace(shape=(0, 0, 3))),
            (True, self.frame), (True, self.frame), (True, self.frame), (True, self.frame),
        ]
        self.cv.cvtColor.return_value.mean.side_effect = [0, 255, 64, 120]
        self.cv.cvtColor.return_value.std.side_effect = [0, 25]
        self.detect.side_effect = RuntimeError
        with Camera() as cam:
            self.assertEqual([cam.sample().quality for _ in range(7)], ["unavailable"] * 2 + ["unknown"] * 5)
        self.detect.assert_called_once()

    def test_only_single_face_reveals_region_without_coordinates(self):
        left, middle, right = [(x, 30, 60, 60) for x in (20, 280, 540)]
        self.verifier.detectMultiScale.return_value = (left, right)
        self.detect.side_effect = [(), (left, right), (left,), (middle,), (right,), ((630, 0, 60, 60),)]
        with Camera(1) as cam:
            self.assertEqual(cam.sample(), Sample(quality="no_detection"))
            self.assertEqual(cam.sample(), Sample(quality="ambiguous"))
            for region in (Region.LEFT, Region.CENTER, Region.RIGHT):
                self.assertEqual(cam.sample(), Sample(region, "single"))
            self.assertEqual(cam.sample().quality, "unknown")
        self.cv.VideoCapture.assert_called_once_with(1)
        self.capture.release.assert_called_once()

    def test_second_cascade_matches_geometry_and_does_not_prefer_largest(self):
        face, other = (40, 100, 70, 70), (330, 50, 220, 220)
        self.detect.return_value = (other, face)
        self.verifier.detectMultiScale.side_effect = [
            ((42, 99, 69, 69),), (face, other), (), ((245, 20, 50, 50),),
        ]
        with Camera() as cam:
            self.assertEqual(cam.sample(), Sample(Region.LEFT, "single"))
            self.assertEqual(cam.sample().quality, "ambiguous")
            self.assertEqual(cam.sample().quality, "unknown")
            self.assertEqual(cam.sample().quality, "unknown")
            self.assertEqual(cam.stats, dict(multi_raw=4, one_verified=1, multi_verified=1, inconclusive=2))

    def test_near_duplicate_is_merged_but_distinct_overlapping_faces_remain(self):
        first, second = (25, 50, 100, 100), (97, 50, 100, 100)
        self.detect.side_effect = [(first, (27, 53, 101, 101)), (first, second)]
        self.verifier.detectMultiScale.return_value = (first, second)
        with Camera() as cam:
            self.assertEqual(cam.sample(), Sample(Region.LEFT, "single"))
            self.assertEqual(cam.sample().quality, "ambiguous")
            self.assertEqual(cam.stats["duplicate"], 1)
            self.verifier.detectMultiScale.assert_called_once()

    def test_match_boxes_across_cascades_not_just_counts(self):
        left, right, middle = (20, 40, 90, 90), (470, 40, 80, 80), (260, 70, 90, 90)
        self.detect.return_value = (left, right)
        self.verifier.detectMultiScale.side_effect = [
            (middle, left), (right, left), (middle, (130, 90, 60, 60)),
            ((5, 40, 90, 90), (35, 40, 90, 90)),
        ]
        with Camera() as cam:
            self.assertEqual(cam.sample(), Sample(Region.LEFT, "single"))
            self.assertEqual(cam.sample().quality, "ambiguous")
            self.assertEqual(cam.sample().quality, "unknown")
            self.assertEqual(cam.sample().quality, "unknown")
            self.assertEqual(cam.stats["different_locations"], 1)
