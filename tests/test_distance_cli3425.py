"""Run the distance CLI with a fixed synthetic face and isolated history."""
import json
import os
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_calibration341 import FACE, pose

from kristina_brain.autonomous import people_cli, stability3424
from kristina_brain.autonomous.people34 import SAMPLES, register, session, storage
from kristina_brain.clock import FixedClock


class DistanceCliTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        db_path = self.root / "runtime" / "people.db"
        self.report = db_path.with_name("face-distance.json")
        self.alias = "PrivateSyntheticName"
        with storage(db_path) as db:
            self.uid = register(db, self.alias, [pose(0)] * SAMPLES)
            clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
            with session(db, 0, clock=clock, signal=lambda _: "simulated") as visitor:
                for n in range(26):
                    visitor.feed(FACE, n / 5, self.uid)
            self.assertEqual(db.execute("SELECT count(*) FROM encounters").fetchone()[0], 1)
        self.addCleanup(self.assert_unchanged, db_path, db_path.read_bytes())
        for filename in ("people-sensor.json", "face-stability.json", "camera-check.json"):
            path = db_path.with_name(filename)
            path.write_bytes(b'{"previous":true}\n')
            self.addCleanup(self.assert_unchanged, path, path.read_bytes())

        self.addCleanup(os.umask, os.umask(0o077))
        ticks = count()
        timer = SimpleNamespace(monotonic=lambda: next(ticks) / 2, sleep=lambda _: None)
        self.enterContext(patch.object(stability3424, "time", timer))
        self.open_camera = self.enterContext(patch.object(stability3424, "Camera"))
        self.camera = self.open_camera.return_value.__enter__.return_value
        self.camera.stats = Counter()
        self.camera.vector = pose(0)
        self.camera.box = (100, 50, 210, 210)
        self.camera.sample.return_value = FACE

    def assert_unchanged(self, path, before):
        self.assertEqual(path.read_bytes(), before)

    def cli(self, root, *args):
        with patch.object(sys, "argv", ["people.py", *args]), redirect_stdout(StringIO()) as output:
            people_cli.main(root)
        return output.getvalue()

    def test_one_fixed_position_cannot_establish_a_distance_map(self):
        output = self.cli(self.root, "--distance-map", self.alias)
        self.open_camera.return_value.__exit__.assert_called_once()
        raw = self.report.read_text()
        data = json.loads(raw)
        self.assertEqual(data["version"], "34.2.5")
        phases = data["phases"]
        self.assertEqual(len(phases), 6)
        self.assertEqual(len({p["target_px"] for p in phases}), 5)
        self.assertEqual(phases[0]["target_px"], phases[-1]["target_px"])
        self.assertTrue(all(p["frames"] > 0 for p in phases))
        self.assertIsNone(data["best_px"])
        for private in (self.alias, self.uid):
            self.assertNotIn(private.casefold(), (raw + output).casefold())

        # The completed report alone must be sufficient for offline review.
        offline = self.root / "offline"
        runtime = offline / "runtime"
        runtime.mkdir(parents=True)
        (runtime / self.report.name).write_text(raw)
        self.open_camera.reset_mock()
        review = self.cli(offline, "--distance-report")
        self.assertIn("34.2.5", review)
        self.open_camera.assert_not_called()
        self.assertFalse((runtime / "people.db").exists())

    def test_interruption_keeps_the_last_complete_map_and_releases_camera(self):
        previous = b'{"completed":true}\n'
        self.report.write_bytes(previous)
        self.camera.sample.side_effect = [FACE, FACE, KeyboardInterrupt()]
        self.cli(self.root, "--distance-map", self.alias)
        self.open_camera.return_value.__exit__.assert_called_once()
        self.assert_unchanged(self.report, previous)
