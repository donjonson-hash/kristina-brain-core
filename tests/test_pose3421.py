"""Synthetic grayscale crops only."""
import math
import unittest

from kristina_brain.autonomous.pose3421 import measure

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


@unittest.skipUnless(cv2 is not None, "requires OpenCV")
class PoseTests(unittest.TestCase):
    @staticmethod
    def scene(size, angle=0., right=1., gain=1.):
        y, x = np.mgrid[:size, :size]
        dx = .2 * math.cos(math.radians(angle))
        dy = .2 * math.sin(math.radians(angle))
        eyes = ((.55-dx)*size, (.4-dy)*size, (.55+dx)*size, (.4+dy)*size)
        image = np.full(x.shape, 200.)
        for u, v, weight in [(*eyes[:2], 1.), (*eyes[2:], right)]:
            image -= weight * 160 * np.exp(-((x-u)**2 + (y-v)**2) / (.035*size)**2)
        return np.uint8(image * gain), eyes

    def test_geometry_scale_and_illumination(self):
        reference = measure(cv2, *self.scene(240))
        self.assertGreater(reference.eye_detail, .3)
        for size, angle, gain in [(96, -12., .65), (160, 0., 1.), (384, 13., .8)]:
            crop, eyes = self.scene(size, angle, gain=gain)
            crop.setflags(write=False)
            pose = measure(cv2, crop, eyes)
            self.assertAlmostEqual(pose.offset, .05)
            self.assertAlmostEqual(pose.roll, angle)
            self.assertAlmostEqual(pose.eye_detail, reference.eye_detail, delta=.03)

    def test_detail_requires_both_eyes(self):
        clear, faint, missing = [measure(cv2, *self.scene(160, right=r)).eye_detail for r in (1., .3, 0.)]
        self.assertGreater(clear, faint)
        self.assertGreater(faint, missing)
        self.assertEqual(missing, 0.)
        crop, eyes = self.scene(160)
        self.assertEqual(measure(cv2, np.zeros_like(crop), eyes).eye_detail, 0.)

    def test_invalid_geometry_cannot_produce_a_measurement(self):
        crop, _ = self.scene(120)
        for eyes in [(30, 40, 30, 40), (30, 40, 121, 40), (30, math.nan, 80, 40)]:
            with self.assertRaises(ValueError):
                measure(cv2, crop, eyes)
