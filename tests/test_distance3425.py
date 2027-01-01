"""Check that changing image scale is distinguishable from lighting, motion and missing data."""
from unittest import TestCase

from test_calibration341 import pose

from kristina_brain.autonomous import distance3425 as distance
from kristina_brain.autonomous.stability3424 import _Phase


class MapTests(TestCase):
    def rows(self):
        rows = []
        for name, px in distance.TARGETS.items():
            phase = _Phase()
            # 250 px is perfect on usable frames, but loses three frames.
            hits = {170: 2, 190: 4, 210: 6, 230: 8, 250: 7}[px]
            metrics = dict.fromkeys(distance.LIMITS, 0.)
            metrics.update(brightness=100., face_px=px)
            enrolled = {"A": [pose(0)] * 6 + [pose(65)] * 6}
            for n in range(10):
                missing = px == 250 and n >= hits
                vector = None if missing else pose(0 if n < hits else 32)
                phase.observe("single", vector, [], "eyes_missing", metrics, enrolled, "A")
            rows.append(distance._summary(phase, name))
        return rows

    def test_rank_counts_all_frames_and_pools_the_control(self):
        rows = self.rows()
        rows[-1].update(matched=12, frames=24, in_band=24, match_fraction=.5)
        result = distance.evaluate(rows)
        self.assertEqual(result["best_px"], 230)
        self.assertEqual(result["rates"]["210"], round(18/34, 4))
        self.assertEqual(result["rates"]["250"], .7)
        self.assertEqual(rows[1]["match_given_usable"], 1.)

    def test_confounds_cannot_win_and_drift_prevents_a_conclusion(self):
        rows = self.rows()
        rows[2]["metrics"]["brightness"] += 30
        rows[1]["metrics"]["tilt_deg"] += 10
        result = distance.evaluate(rows)
        self.assertEqual(result["best_px"], 210)
        self.assertNotIn("230", result["rates"])
        self.assertEqual(rows[1]["excluded"], ["tilt_deg"])
        rows[-1]["score"]["median"] -= .06
        result = distance.evaluate(rows)
        self.assertIsNone(result["best_px"])
        self.assertEqual(result["reason"], "drift")

    def test_tie_and_unreached_target_are_not_unique_winners(self):
        rows = self.rows()
        rows[2]["in_band"] = 4
        rows[1]["matched"] = 6
        result = distance.evaluate(rows)
        self.assertIsNone(result["best_px"])
        self.assertEqual(result["reason"], "tie")
        self.assertIn("size", rows[2]["excluded"])

    def test_alignment_needs_three_consecutive_observations_for_each_target(self):
        guide = distance._Guide(lambda s: s)
        for t, px in enumerate([210, 210, None, 211, 214]):
            self.assertFalse(guide("start", t, px))
        self.assertTrue(guide("start", 5, 210))
        self.assertFalse(guide("closest", 3, 250))

    def test_no_detections_cannot_be_reported_as_eye_failures(self):
        rows = [distance._summary(_Phase(), k) for k in distance.TARGETS]
        self.assertIsNone(rows[0]["eye_fraction"])
        result = distance.evaluate(rows)
        self.assertIsNone(result["best_px"])
        self.assertEqual(result["reason"], "control")
