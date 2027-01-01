"""Observe the live report before and after stopping a synthetic camera."""
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_calibration341 import FACE, pose

from kristina_brain.autonomous import people34, people_cli
from kristina_brain.autonomous.vision33 import GREETING
from kristina_brain.clock import FixedClock


class GapReportTests(TestCase):
    def observe(self, *trailing_angles):
        path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        report = path.with_name("people-sensor.json")
        db = self.enterContext(people34.storage(path))
        alias = "privateAlias"
        uid = people34.register(db, alias, [pose(0)] * people34.SAMPLES)
        clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        # End before the periodic snapshot and the four-second follow-up.
        angles = [0] * 10 + [26, *trailing_angles]
        diagnostics = {}
        frames = iter(angles)
        timer = SimpleNamespace(monotonic=iter(n / 5 for n in range(len(angles))).__next__, sleep=lambda _: None)
        messages = []
        camera = SimpleNamespace(box=(100, 50, 160, 160))

        def capture():
            angle = next(frames, None)
            if angle is None:
                self.before_stop = json.loads(report.read_text())
                raise KeyboardInterrupt
            if angle == "eyes_missing":
                diagnostics["reason"] = angle
                camera.vector = None
            else:
                camera.vector = pose(angle)
            return FACE

        camera.sample = capture
        with (patch.object(people34, "SystemClock", return_value=clock),
              patch.object(people_cli, "time", timer),
              patch.object(people_cli, "say", lambda msg: messages.append(msg) or "printed"),
              patch.object(people_cli, "show"), self.assertRaises(KeyboardInterrupt)):
            people_cli.watch(path, camera, db, 0, None, diagnostics, [])
        self.assertEqual(messages.count(GREETING), 1)
        self.assertEqual(db.execute("SELECT count(*) FROM encounters").fetchone()[0], 1)
        raw = report.read_text()
        for term in (uid, alias, "vector", "box", "eye_detail"):
            self.assertNotIn(term, raw)
        data = json.loads(raw)
        self.assertEqual(data["version"], people_cli.STAGE)
        self.assertFalse(data["pending"])
        self.assertEqual(data["frames"], len(angles))
        return data

    def test_ctrl_c_finishes_an_open_gap(self):
        data = self.observe()
        self.assertEqual(data["break_reasons"], {"interrupted": 1})
        self.assertEqual(data["recent_gaps"][-1]["outcome"], "interrupted")

    def test_low_match_is_reported_immediately_and_not_recounted_at_stop(self):
        data = self.observe(60)
        self.assertEqual(self.before_stop["break_reasons"], {"low": 1})
        self.assertEqual(self.before_stop["recent_gaps"][-1]["trigger"], "near")
        self.assertEqual(data["break_reasons"], {"low": 1})
        self.assertEqual(data["continuity"]["broken"], 1)

    def test_eye_wait_is_not_a_match_and_has_a_separate_counter(self):
        data = self.observe(0, "eyes_missing", 0)
        gap = data["recent_gaps"][-1]
        self.assertTrue(gap["eye_wait"])
        self.assertEqual([s["code"] for s in gap["trace"]], ["near", "matched", "eyes_missing", "matched"])
        self.assertEqual(data["quality"], {"matched": 12, "unmatched": 1, "unusable": 1})
        self.assertEqual(data["continuity"]["eye_waits"], 1)
        self.assertEqual(data["continuity"]["eye_recovered"], 1)
        self.assertEqual(data["continuity"]["recovered"], 1)

    def test_interruption_while_waiting_is_not_a_recovery(self):
        data = self.observe(0, "eyes_missing")
        self.assertTrue(self.before_stop["pending"])
        self.assertEqual(self.before_stop["continuity"]["eye_waits"], 1)
        self.assertEqual(data["continuity"]["eye_broken"], 1)
        self.assertEqual(data["break_reasons"], {"interrupted": 1})
