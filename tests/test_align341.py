"""Check coordinate stability, rejection of competing landmarks, and scale handling."""
import math
import unittest
from unittest.mock import MagicMock

import test_face34 as portraits

from kristina_brain.autonomous.align341 import landmarks
from kristina_brain.autonomous.face34 import _cascades

cv = portraits.cv2


@unittest.skipUnless(cv is not None and hasattr(cv, "CascadeClassifier"), "requires OpenCV with Haar cascades")
class AlignmentTests(unittest.TestCase):
    def test_landmarks_return_to_original_coordinates_under_geometry_and_light(self):
        _, detectors = _cascades(cv)
        portrait = portraits.ExtractionTests.portrait()
        for angle, scale, gain, offset in [(0, 1, 1, 0), (-10, .65, .53, 10), (10, 1.22, 1.13, 13)]:
            with self.subTest(angle=angle, scale=scale):
                transform = cv.getRotationMatrix2D((125, 125), angle, scale)
                transform[:, 2] += 55
                view = cv.warpAffine(cv.convertScaleAbs(portrait, alpha=gain, beta=offset),
                                     transform, (360, 360), borderMode=cv.BORDER_REPLICATE)
                x, y, side = round(180-83*scale), round(180-74*scale), round(168*scale)
                crop = cv.cvtColor(view[y:y+side, x:x+side], cv.COLOR_BGR2GRAY)
                eyes = landmarks(cv, crop, detectors)
                self.assertIsNotNone(eyes)
                lx, ly, rx, ry = eyes
                self.assertAlmostEqual(math.hypot(rx-lx, ry-ly) / scale, 60, delta=4)
                self.assertAlmostEqual(math.degrees(math.atan2(ly-ry, rx-lx)), angle, delta=3)
                self.assertAlmostEqual((lx+rx)/2+x, 180, delta=7)
                self.assertAlmostEqual((ly+ry)/2+y, 180-14*scale, delta=6)

    def test_multiple_pairs_and_conflicting_scales_are_rejected(self):
        gray = cv.cvtColor(portraits.ExtractionTests.portrait()[51:219, 42:210], cv.COLOR_BGR2GRAY)
        detector = MagicMock()
        detector.detectMultiScale.return_value = [(23, 32, 28, 28), (75, 32, 28, 28),
                                                    (38, 32, 28, 28), (90, 32, 28, 28)]
        diagnostic = {}
        self.assertIsNone(landmarks(cv, gray, [detector], diagnostics=diagnostic))
        self.assertEqual(diagnostic["reason"], "eyes_multiple")
        detector.detectMultiScale.side_effect = [
            [(20, 30, 30, 30), (80, 30, 30, 30)],
            [(57, 60, 36, 36), (125, 60, 36, 36)],
            [(66, 69, 42, 42), (145, 69, 42, 42)],
        ]
        self.assertIsNone(landmarks(cv, gray, [detector], diagnostics=diagnostic))
        self.assertEqual(diagnostic["reason"], "eyes_conflict")

    def test_single_eye_does_not_produce_an_estimated_pair(self):
        gray = cv.cvtColor(portraits.ExtractionTests.portrait()[51:219, 42:210], cv.COLOR_BGR2GRAY)
        detector = MagicMock()
        detector.detectMultiScale.return_value = [(30, 30, 31, 31)]
        self.assertIsNone(landmarks(cv, gray, [detector]))

    def test_native_halves_can_recover_two_observed_eyes_but_not_one(self):
        gray = cv.cvtColor(portraits.ExtractionTests.portrait()[51:219, 42:210], cv.COLOR_BGR2GRAY)
        detector = MagicMock()
        real = _cascades(cv)[1][0]

        def local_only(roi, **params):
            # Simulate a failure of all full-width passes, keeping the real local cascade.
            return () if roi.shape[1] > 84 else real.detectMultiScale(roi, **params)

        detector.detectMultiScale.side_effect = local_only
        diagnostics = {}
        lx, ly, rx, ry = landmarks(cv, gray, [detector], diagnostics=diagnostics)
        self.assertAlmostEqual(lx, 53, delta=4)
        self.assertAlmostEqual(rx, 113, delta=4)
        self.assertAlmostEqual(ly, ry, delta=3)
        self.assertNotIn("reason", diagnostics)
        for start in (0, 84):
            masked = gray.copy()
            masked[:, start:start+84] = 115
            self.assertIsNone(landmarks(cv, masked, [detector], diagnostics=diagnostics))
            self.assertEqual(diagnostics["reason"], "eyes_missing")

    def test_native_halves_reject_duplicate_or_disagreeing_evidence(self):
        gray = cv.cvtColor(portraits.ExtractionTests.portrait()[51:219, 42:210], cv.COLOR_BGR2GRAY)
        detector = MagicMock()
        diagnostics = {}
        left, right = (37, 41, 30, 30), (13, 41, 30, 30)
        detector.detectMultiScale.side_effect = [()] * 6 + [[left], [right], [left], [right, (2, 41, 28, 28)]]
        self.assertIsNone(landmarks(cv, gray, [detector], diagnostics=diagnostics))
        self.assertEqual(diagnostics["reason"], "eyes_multiple")
        detector.detectMultiScale.side_effect = [()] * 6 + [[left], [right], [(26, 41, 30, 30)], [right]]
        self.assertIsNone(landmarks(cv, gray, [detector], diagnostics=diagnostics))
        self.assertEqual(diagnostics["reason"], "eyes_conflict")
