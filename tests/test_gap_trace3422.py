"""Distinguish rejection from a late positive without changing the decision."""
import unittest

from kristina_brain.autonomous.continuity342 import Continuity

BOX = (100, 50, 160, 160)


class GapTraceTests(unittest.TestCase):
    def attempt(self):
        tracker = Continuity()
        tracker.update(0., "single", True, "original", BOX)
        tracker.update(.22, "single", False, "near", BOX, near_current=True)
        return tracker

    def test_timeout_preserves_the_actual_frame_without_accepting_it(self):
        for same, code in ((True, "matched"), (False, "low")):
            with self.subTest(same=same):
                tracker = self.attempt()
                tracker.update(.65, "single", False, "near", BOX, near_current=True)
                tracker.update(1.124, "single", same, "original" if same else code, BOX)
                gap = tracker.recent[-1]
                self.assertEqual(gap["outcome"], "timeout")
                self.assertEqual(gap["phase"], "first")
                self.assertEqual(gap["phase_ms"] - gap["phase_limit_ms"], 224)
                self.assertEqual(gap["trace"][-1], {"ms": 1124, "code": code})
                self.assertFalse(tracker.supported(1.124))
                self.assertEqual(tracker.stats["recovered"], 0)

    def test_second_deadline_is_relative_to_the_first_match(self):
        for t, same, result in ((.675, False, "confirmation_lost"), (1.045, True, "recovered"),
                                (1.046, True, "confirmation_lost")):
            with self.subTest(t=t):
                tracker = self.attempt()
                tracker.update(.445, "single", True, "original", BOX)
                tracker.update(t, "single", same, "original" if same else "eyes_conflict", BOX)
                gap = tracker.recent[-1]
                self.assertEqual(gap["outcome"], result)
                self.assertEqual(gap["phase"], "second")
                self.assertEqual(gap["phase_ms"], round(t * 1000) - 445)
                self.assertEqual(gap["phase_limit_ms"], 600)
                self.assertEqual([step["code"] for step in gap["trace"]],
                                 ["near", "matched", "matched" if same else "eyes_conflict"])

    def test_counts_survive_eviction_and_include_signal_loss(self):
        tracker = self.attempt()
        tracker.update(.4, "unavailable", False, None, None)
        for n in range(1, 35):
            tracker.update(n, "single", True, "both", BOX)
            tracker.update(n + .2, "no_detection", False, None, None)
            tracker.update(n + .4, "no_detection", False, None, None)
        self.assertEqual(len(tracker.recent), 32)
        self.assertEqual(tracker.break_reasons, {"no_detection": 34, "unavailable": 1})
        self.assertEqual(tracker.break_reasons.total(), tracker.stats["broken"])
