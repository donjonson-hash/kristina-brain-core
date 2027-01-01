"""Exercise snapshot boundaries with a live temporary WAL and real clocked turns."""
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.day02 import prepare, verify
from kristina_brain.autonomous.live import Scheduler, owner
from kristina_brain.clock import FixedClock

ZONE = "Asia/Colombo"


class Day02Tests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source = root / "world.db"
        self.destination = root / "experiment"
        self.clone = self.destination / "world.db"
        self.baseline = self.destination / "baseline.db"
        self.clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
        self.enterContext(owner(self.source))
        self.core = await self.enterAsyncContext(AutonomousCore(self.source, clock=self.clock))
        self.scheduler = Scheduler(self.core)

        # Hold a reader on the pre-observation snapshot so a plain file copy
        # would miss the committed event, memory and subsequent ticks.
        reader = self.enterContext(closing(sqlite3.connect(self.source)))
        reader.execute("BEGIN")
        self.assertEqual(reader.execute("SELECT count(*) FROM autonomous_events").fetchone()[0], 0)
        await self.core.process({
            "type": "lab_observation", "id": "cloud", "text": "Собираются тучи.",
            "reaction": "curiosity", "intensity": .8, "expectation": "lab.rain",
        })
        self.clock.advance(hours=1)
        await self.scheduler.begin(60, ZONE)
        await self.scheduler.step()
        self.clock.advance(minutes=1)
        await self.scheduler.step()
        self.assertGreater(self.source.with_suffix(".db-wal").stat().st_size, 0)

    async def test_live_backup_inherits_memory_without_sharing_future_turns(self):
        before = await self.scheduler.view()
        original = await self.core.memory("mock.cloud")
        intentions = await self.core._db.private_intentions()
        self.assertIn("lab.rain", intentions)
        await self.core._db.request_stop()
        prepare(self.source, self.destination)
        verify(self.destination)
        self.assertTrue(await self.core._db.stop_requested())
        self.assertFalse(self.source.samefile(self.clone))
        self.assertFalse(self.baseline.samefile(self.clone))
        with closing(sqlite3.connect(self.baseline.as_uri() + "?mode=ro", uri=True)) as db:
            data, stop = db.execute("SELECT data,stop FROM autonomous_runtime").fetchone()
            self.assertTrue(json.loads(data)["running"])
            self.assertEqual(stop, 1)
        frozen = self.baseline.read_bytes()
        self.clock.advance(minutes=1)
        async with AutonomousCore(self.clone, clock=self.clock) as fork:
            scheduler = Scheduler(fork)
            inherited = await scheduler.view()
            self.assertFalse(inherited["running"])
            self.assertFalse(await fork._db.stop_requested())
            self.assertEqual(inherited["history"], before["history"])
            self.assertEqual(await fork.memory("mock.cloud"), original)
            self.assertEqual(await fork._db.private_intentions(), intentions)
            await scheduler.begin(60, ZONE)
            await fork.process({
                "type": "lab_observation", "id": "rain", "text": "Пошёл дождь.",
                "reaction": "neutral", "intensity": 0., "resolves": "lab.rain",
            })
            tick = await scheduler.step()
            self.assertEqual(tick["seq"], before["ticks"] + 1)
            self.assertEqual((await scheduler.view())["events"], before["events"] + 1)
            await scheduler.finish()
        self.assertEqual(self.baseline.read_bytes(), frozen)
        self.assertEqual(await self.scheduler.view(), before)
        self.assertEqual(await self.core._db.private_intentions(), intentions)
        self.assertTrue(await self.core._db.stop_requested())

    async def test_duplicate_preparation_never_replaces_a_branch(self):
        prepare(self.source, self.destination)
        marker = self.destination / "existing-notes"
        marker.write_text("keep")
        files = [marker, self.baseline, self.clone, self.destination / "manifest.json", self.destination / "room.json"]
        before = [p.read_bytes() for p in files]
        self.clock.advance(minutes=1)
        await self.scheduler.step()
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.destination)
        self.assertEqual([p.read_bytes() for p in files], before)

    async def test_substituted_clone_cannot_point_back_at_source(self):
        prepare(self.source, self.destination)
        self.clone.unlink()
        self.clone.symlink_to(self.source)
        with self.assertRaises(ValueError):
            verify(self.destination)

    async def test_valid_sqlite_with_missing_history_is_not_a_valid_clone(self):
        prepare(self.source, self.destination)
        with closing(sqlite3.connect(self.clone)) as db, db:
            db.execute("DELETE FROM autonomous_ticks")
        with self.assertRaises(ValueError):
            verify(self.destination)
