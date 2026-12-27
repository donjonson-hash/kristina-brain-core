import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from kristina_brain.autonomous.calibrate341 import add_views, calibrate, reset_views
from kristina_brain.autonomous.face34 import DIM, identify, match
from kristina_brain.autonomous.mock import Region, Sample
from kristina_brain.autonomous.people34 import profiles, register, session, storage
from kristina_brain.autonomous.people_cli import report_counts
from kristina_brain.clock import FixedClock


def pose(degrees):
    angle = math.radians(degrees)
    return [math.cos(angle), math.sin(angle)] + [0.] * (DIM-2)


FACE = Sample(Region.CENTER, "single")


class CalibrationTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        self.db = self.enterContext(storage(self.path))
        self.a = register(self.db, "А", [pose(0)] * 6)
        self.b = register(self.db, "Б", [pose(90)] * 6)
        self.clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))

    def test_explicit_views_improve_recall_without_identity_drift(self):
        self.assertIsNone(identify(pose(30), profiles(self.db)))
        with session(self.db, 0, signal=lambda _: "simulated", clock=self.clock) as v:
            for n in range(30):
                v.feed(FACE, n / 5, self.a)
        history = list(self.db.execute("SELECT * FROM encounters"))
        add_views(self.db, self.a, [[pose(16)] * 6])
        known = profiles(self.db)
        self.assertEqual(match(pose(30), known), (self.a, "additional"))
        self.assertEqual(identify(pose(90), known), self.b)
        self.assertIsNone(identify(pose(51), known))
        for view in ([pose(30)] * 6, [pose(90)] * 6, [pose(10)] * 5 + [pose(90)]):
            with self.assertRaises(ValueError):
                add_views(self.db, self.a, [view])
            self.assertEqual(profiles(self.db), known)
        reset_views(self.db, "А")
        self.assertEqual(profiles(self.db)[self.a], [pose(0)] * 6)
        self.assertEqual(history, list(self.db.execute("SELECT * FROM encounters")))

    def test_no_cross_view_votes_or_cross_profile_ties(self):
        a = [pose(0)] * 2 + [pose(41)] * 4
        self.assertIsNone(identify(pose(0), {"a": a + a}))
        self.assertIsNone(identify(pose(18), {"a": [pose(0)]*6 + [pose(16)]*6, "b": [pose(26)]*6}))
        self.assertIsNone(identify(pose(0), {"a": [pose(0)]*7}))

    def test_interrupted_calibration_never_commits(self):
        camera = SimpleNamespace(vector=pose(0))
        times = iter(range(200))
        timer = SimpleNamespace(monotonic=lambda: next(times)*.4, sleep=lambda _: None)
        calls = iter([FACE]*21 + [Sample(quality="ambiguous")])
        camera.sample = lambda: next(calls)
        with patch("kristina_brain.autonomous.calibrate341.time", timer), self.assertRaises(ValueError):
            calibrate(camera, self.db, "А", str)
        self.assertEqual(len(profiles(self.db)[self.a]), 6)
        self.assertEqual(self.db.execute("SELECT count(*) FROM encounters").fetchone()[0], 0)

    def test_reacquire_same_person_only_before_deadline(self):
        with session(self.db, 0, signal=lambda _: "simulated", clock=self.clock) as v:
            events = []
            for n in range(26):
                events.extend(v.feed(FACE, n/5, None if 5 <= n <= 10 else self.a))
            self.assertEqual([e["event"] for e in events], ["arrival", "followup"])
            self.assertEqual(events[1]["outcome"], "visible")

    def test_no_positive_if_last_identity_unconfirmed(self):
        with session(self.db, 0, signal=lambda _: "simulated", clock=self.clock) as v:
            events = []
            for n in range(35):
                events.extend(v.feed(FACE, n/5, None if 12 <= n <= 23 else self.a))
            self.assertEqual(events[1]["outcome"], "unknown")
            self.assertEqual(len(events), 2)

    def test_summary_has_only_counts_and_no_labels(self):
        report_counts(self.path, Counter(matched=2,unusable=1), Counter(original=2,eyes=1))
        data = json.loads((self.path.parent/"people-sensor.json").read_text())
        self.assertEqual(data["frames"], 3)
        self.assertEqual(data["reasons"], {"original": 2, "eyes": 1})
        self.assertNotIn(self.a, str(data))
