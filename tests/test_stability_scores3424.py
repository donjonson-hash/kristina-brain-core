"""Target scores, competition, independent alignment routes and sampling denominators."""
from unittest import TestCase

from test_calibration341 import pose

from kristina_brain.autonomous import face34
from kristina_brain.autonomous.stability3424 import _Phase


class StabilityScores(TestCase):
    def test_target_score_is_retained_when_another_profile_wins(self):
        people = {"A": [pose(0)] * 6, "B": [pose(90)] * 6}
        phase = _Phase()
        for angle in (0, 90, 26):
            phase.observe("single", pose(angle), [], "", {}, people, "A")
        phase.observe("single", None, [], "eyes_missing", {}, people, "A")
        phase.observe("no_detection", pose(0), [1.], "", {}, people, "A")
        row = phase.summary("front")
        self.assertEqual(row["decisions"], {"matched": 1, "other": 1, "near": 1, "eyes_missing": 1})
        self.assertEqual(row["score"]["median"], .8988)
        self.assertIsNone(row["score"]["p10"])
        self.assertEqual(row["match_fraction"], .2)
        self.assertEqual(row["match_given_usable"], .3333)

    def test_additional_and_native_scores_remain_separate(self):
        people = {"A": [pose(0)] * 6 + [pose(60)] * 6}
        values = {}
        decision = face34.compare(pose(60), people, current="A", measurements=values)
        self.assertEqual(decision, ("A", "additional", False))
        self.assertAlmostEqual(values["original"], .5)
        self.assertAlmostEqual(values["additional"], 1.)
        self.assertNotIn("margin", values)
        decision = face34.compare(pose(120), people, current="A", native=pose(0), measurements=values)
        self.assertEqual(decision, ("A", "native_only", False))
        self.assertAlmostEqual(values["original"], 1.)
        self.assertAlmostEqual(values["additional"], .5)
        self.assertAlmostEqual(values["score"], 1.)
        face34.compare([], people, current="A", measurements=values)
        self.assertFalse(values)

    def test_high_score_is_not_a_match_when_profiles_compete(self):
        people = {"A": [pose(0)] * 6, "B": [pose(12)] * 6}
        phase = _Phase()
        for _ in range(6):
            phase.observe("single", pose(12), [], "", {}, people, "A")
        row = phase.summary("left")
        self.assertGreater(row["score"]["p10"], .92)
        self.assertLess(row["medians"]["margin"], 0.)
        self.assertEqual(row["decisions"], {"conflict": 6})
        self.assertEqual(row["matched"], 0)

    def test_missing_faces_do_not_generate_a_similarity_score(self):
        phase = _Phase()
        phase.observe("ambiguous", None, [], "", {}, {}, "A")
        row = phase.summary("far")
        self.assertIsNone(row["score"]["median"])
        self.assertIsNone(row["match_given_usable"])
        self.assertEqual(row["match_fraction"], 0.)
