"""Model-free smoke checks. Only generated portraits, no camera or personal media."""
import math
import unittest

from kristina_brain.autonomous.face34 import DIM, extract, identify, similar

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


class MatchingTests(unittest.TestCase):
    def test_reject_invalid_missing_and_ambiguous_enrollments(self):
        a = [1.] + [0.] * (DIM - 1)
        b = [0., 1.] + [0.] * (DIM - 2)
        near = [.98, math.sqrt(1 - .98**2)] + [0.] * (DIM - 2)
        self.assertIsNone(identify(a, {}))
        self.assertIsNone(identify(a, {"A": [a, a]}))
        self.assertIsNone(identify(a, {"A": [a, a, b]}))
        self.assertIsNone(identify(a, {"A": [a] * 3, "B": [near] * 3}))
        self.assertIsNone(identify(a, {"A": [a] * 3, "B": [b[:-1]] * 3}))
        for malformed in [a[1:], [float("nan")] + a[1:], [0.] * DIM, [True] + a[1:]]:
            self.assertFalse(similar(a, malformed))
            self.assertIsNone(identify(malformed, {"A": [a] * 3}))


@unittest.skipUnless(cv2 is not None and hasattr(cv2, "CascadeClassifier"), "requires OpenCV with Haar cascades")
class ExtractionTests(unittest.TestCase):
    @staticmethod
    def portrait(eye=30, brow=28, nose=20, mouth=44, hair=-60):
        y, x = np.mgrid[-125:125, -125:125]
        radius = (x / 77)**2 + (y / 97)**2
        image = np.where(radius < 1, 205 - 50 * radius, 65)
        image[(radius < 1) & (y < hair + .004*x*x)] = 32
        for u, v, w, h, value in [
            (eye, -15, 22, 12, -83), (eye, -brow, 22, 4, -80),
            (eye, -14, 14, 4, 92), (eye, -14, 4, 5, -156),
            (12, 4, 8, 18, -28), (8, nose, 6, 5, -85), (0, 16, 9, 8, 46),
            (0, mouth, 23, 6, -90), (0, mouth + 12, 18, 6, -25),
        ]:
            image += value * np.exp(-((np.abs(x) - u) / w)**2 - ((y - v) / h)**2)
        image = cv2.GaussianBlur(np.uint8(np.clip(image, 0, 255)), (5, 5), 1.5)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    def feature(self, frame):
        vector = extract(cv2, frame, (42, 51, 168, 168))
        self.assertIsNotNone(vector)
        self.assertEqual(len(vector), DIM)
        self.assertAlmostEqual(math.hypot(*vector), 1., places=5)
        return vector

    def test_reject_multiple_degraded_and_unrelated_crops(self):
        image = self.portrait()
        box = (42, 51, 168, 168)
        for invalid in [np.hstack((image, image)), np.zeros_like(image), np.full_like(image, 255),
                        cv2.GaussianBlur(image, (41, 41), 12), image[:, :, 0]]:
            self.assertIsNone(extract(cv2, invalid, box))
        for wrong in [(5, 10, 40, 40), (100, 10, 140, 140), (-1, 10, 180, 180)]:
            self.assertIsNone(extract(cv2, image, wrong))

    def test_aligned_features_separate_two_generated_portraits(self):
        profiles = {}
        for key, image in [("A", self.portrait()), ("B", self.portrait(34, 25, 17, 40, -70))]:
            profiles[key] = [self.feature(cv2.convertScaleAbs(image, alpha=gain, beta=offset))
                             for gain, offset in [(1., 0), (.88, 25), (1.05, 2)]]
        self.assertFalse(similar(profiles["A"][0], profiles["B"][0]))
        rotated = cv2.warpAffine(self.portrait(), cv2.getRotationMatrix2D((125, 125), 4, .97), (250, 250))
        query = self.feature(rotated)
        self.assertEqual(identify(query, profiles), "A")
        self.assertEqual(identify(profiles["B"][0], profiles), "B")
        self.assertIsNone(identify(query, {"B": profiles["B"]}))
