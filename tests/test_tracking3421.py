"""Eligibility, measured timing and the live-loop adapter with synthetic data only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_calibration341 import FACE, pose

from kristina_brain.autonomous import face34, people_cli
from kristina_brain.autonomous.continuity342 import Continuity
from kristina_brain.autonomous.people34 import SAMPLES, register, storage
from kristina_brain.autonomous.pose3421 import Pose

BOX = (100, 50, 160, 160)


class TrackingTests(TestCase):
    def test_near_is_not_an_identity_and_needs_a_clear_lead(self):
        people = {"A": [pose(0)] * SAMPLES, "B": [pose(90)] * SAMPLES}
        query = pose(26)
        for current in (None, "B"):
            self.assertEqual(face34.compare(query, people, current=current), (None, "near", False))
        self.assertEqual(face34.compare(query, people, current="A"), (None, "near", True))
        self.assertEqual(face34.compare(query, people, native=pose(63), current="A"), (None, "near", False))
        people["B"] = [pose(52)] * SAMPLES
        self.assertEqual(face34.compare(query, people, current="A"), (None, "near", False))

    def test_adaptation_measures_first_match_separately_from_confirmation(self):
        for period, expected in ((.1, 900), (.2, 1300), (.25, 1500)):
            track = Continuity()
            for n in range(9):
                track.update(n*period, "single", True, "original", BOX, pose=Pose(0., 0., .2))
            for n in range(9, 14):
                track.update(n*period, "single", False, "near", BOX, near_current=True, pose=Pose(.06, 0., .2))
            track.update(14*period, "single", True, "original", BOX)
            self.assertFalse(track.supported(14*period))
            track.update(15*period, "single", True, "original", BOX)
            event = track.recent[-1]
            self.assertEqual((event["cue"], event["outcome"]), ("possible_turn", "recovered"))
            self.assertEqual(event["limit_ms"], expected)
            self.assertEqual(event["duration_ms"], round(6000*period))
            self.assertEqual(event["elapsed_ms"], round(7000*period))
            self.assertEqual(track.losses[-1]["duration_ms"], event["duration_ms"])

    def test_wait_budget_is_fixed_and_late_match_does_not_rewrite_a_break(self):
        track = Continuity()
        for n in range(9):
            track.update(n/5, "single", True, "original", BOX)
        for n in range(9, 15):
            track.update(n/5, "single", False, "near", BOX, near_current=True)
        track.update(3.1, "single", False, "near", BOX, near_current=True)
        track.update(3.5, "single", True, "original", BOX)
        self.assertEqual(track.recent[-1]["outcome"], "timeout")
        self.assertEqual(track.recent[-1]["elapsed_ms"], 1500)
        self.assertEqual(track.losses[-1]["duration_ms"], 1900)
        self.assertEqual(track.stats["recovered"], 0)

    def test_live_loop_reports_recovery_without_identifiers_or_positions(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        db = self.enterContext(storage(path))
        alias = "privateAlias"
        uid = register(db, alias, [pose(0)]*SAMPLES)
        native, measurements, messages = [], [], []
        frames = iter(range(24))
        camera = SimpleNamespace(box=BOX, vector=None)

        def capture():
            n = next(frames)
            camera.vector = pose(26 if 17 <= n <= 21 else 0)
            measurements.append(Pose(.07 if 17 <= n <= 21 else 0., 0., .2))
            return FACE

        camera.sample = capture
        timer = iter(n/5 for n in range(24))
        with (patch.object(people_cli, "time", SimpleNamespace(monotonic=timer.__next__, sleep=lambda _: None)),
              patch.object(people_cli, "say", lambda msg: messages.append(msg) or "printed"),
              self.assertRaises(StopIteration)):
            people_cli.watch(path, camera, db, 0, None, {}, native, measurements)
        raw = path.with_name("people-sensor.json").read_text()
        report = json.loads(raw)
        for term in (uid, alias, "offset", "roll", "eye_detail", "vector", "box"):
            self.assertNotIn(term, raw)
        self.assertEqual(report["quality"], {"matched": 19, "unmatched": 5})
        self.assertEqual(report["continuity"]["assisted_checks"], 1)
        self.assertEqual(report["recent_gaps"][0]["cue"], "possible_turn")
        self.assertEqual(report["losses"][0]["duration_ms"], 1200)
        self.assertEqual([r[0] for r in db.execute("SELECT outcome FROM encounters")], ["visible"])
