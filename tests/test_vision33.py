import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment33 import experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.mock import Region, Sample
from kristina_brain.autonomous.vision33 import context, journal
from kristina_brain.autonomous.vision_cli import displayed_quality
from kristina_brain.clock import FixedClock

FACE = Sample(Region.LEFT, "single")
CLEAR = Sample(quality="no_detection")


class VisionTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "vision.db"
        self.clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        self.writes = []
        self.t = 0

    def signal(self, text):
        self.writes.append(text)
        return "printed"

    def open(self, **kwargs):
        return journal(self.path, 0, clock=self.clock, signal=self.signal, **kwargs)

    def feed(self, v, frames):
        events = []
        for sample in frames:
            self.t += .25
            self.clock.advance(seconds=.25)
            events.extend(v.feed(sample, self.t))
        return events

    def test_only_stable_faces_and_continuous_empty_intervals_count(self):
        with self.open() as v:
            self.assertEqual(self.feed(v, [FACE, CLEAR] * 20 + [FACE] * 2), [])
            self.assertEqual(self.feed(v, [Sample(quality="ambiguous")] * 12), [])
            events = self.feed(v, [FACE] * 4 + [Sample(Region.RIGHT, "single")] * 17)
            self.assertEqual([e["event"] for e in events], ["arrival", "followup"])
            self.assertEqual(events[1]["outcome"], "visible")
            self.assertEqual(self.feed(v, [CLEAR] * 12 + [Sample()] + [CLEAR] * 12 + [FACE] * 20), [])
            self.assertEqual(len(self.writes), 1)
            self.assertEqual(self.feed(v, [CLEAR] * 13), [dict(event="exit", id=1)])
            self.assertEqual(self.feed(v, [FACE] * 4)[0]["reason"], "cooldown")

    def test_time_gap_is_not_a_departure_and_unknown_is_not_a_negative(self):
        with self.open() as v:
            self.feed(v, [FACE] * 4 + [CLEAR] * 8)
            self.t += 15
            events = self.feed(v, [CLEAR] * 6 + [FACE] * 40)
            self.assertEqual(events, [dict(event="followup", id=1, outcome="unknown")])
            with self.assertRaises(ValueError):
                v.feed(CLEAR, self.t)
            self.feed(v, [CLEAR] * 13)
            self.clock.advance(minutes=3)
            decision = self.feed(v, [FACE] * 4)[0]
            self.assertEqual(decision["prior"]["effective"], .5)
            self.assertEqual(decision["previous"], 1)

    def test_stop_with_unconfirmed_output_does_not_repeat_on_reopen(self):
        def crash(text):
            self.writes.append(text)
            raise BrokenPipeError()

        with self.assertRaises(BrokenPipeError):
            with journal(self.path, 0, clock=self.clock, signal=crash) as v:
                self.feed(v, [FACE] * 4)
        self.clock.advance(hours=1)
        with self.open() as v:
            self.assertEqual(self.feed(v, [FACE] * 22), [])
            row = v.db.execute("SELECT * FROM encounters").fetchone()
            self.assertEqual((row["receipt"], row["outcome"], row["closure"]), ("pending", "unknown", "interrupted"))
            self.assertEqual(len(self.writes), 1)
            self.feed(v, [CLEAR] * 13)
            self.assertEqual(self.feed(v, [FACE] * 4)[0]["id"], 2)

    def test_same_scene_different_recalled_histories(self):
        visits = {r["case"]: r["events"] for r in asyncio.run(experiment())}
        self.assertEqual([v[3]["reason"] for v in visits.values()], ["ready", "brief_scenes", "ready", "cooldown"])
        for events in visits.values():
            self.assertEqual(events[0]["receipt"], "simulated")
            self.assertEqual(events[3]["previous"], 1)
            self.assertEqual(events[4]["outcome"], "visible")
        self.assertEqual(visits["interrupted"][1]["outcome"], "unknown")
        self.assertEqual(visits["brief"][3]["receipt"], "silent")
        self.assertEqual(visits["visible"][3]["since_signal"], visits["brief"][3]["since_signal"])

    def test_snapshot_changes_decision_but_preserves_world(self):
        path = self.root / "world.db"

        async def seed():
            async with AutonomousCore(path, clock=self.clock) as core:
                await Scheduler(core).begin(60, "Asia/Colombo")
                await core._db.save_fast_state_atomic(core._scope, {"state": dict(energy=.1, curiosity=.7, anxiety=.2)})

        asyncio.run(seed())
        with closing(sqlite3.connect(path)) as db:
            before = list(db.iterdump())
            self.assertEqual(context(path, self.clock)["source"], "snapshot")
            with self.open(world=path) as v:
                self.assertEqual(self.feed(v, [FACE] * 4)[0]["reason"], "reserve")
            with self.assertRaises(ValueError):
                with journal(path, 0, signal=self.signal):
                    self.fail("overwrote live world")
            self.assertEqual(list(db.iterdump()), before)
            self.assertFalse(self.writes)

    def test_flicker_is_quiet_on_screen_but_still_reaches_observation(self):
        multiple = Sample(quality="ambiguous")
        with self.open() as v:
            displayed, events = [""], []
            for sample in [FACE] * 4 + [multiple, FACE] * 15 + [FACE] * 4:
                events.extend(self.feed(v, [sample]))
                q = displayed_quality(v, sample.quality, displayed[-1])
                if q != displayed[-1]:
                    displayed.append(q)
            self.assertEqual(displayed, ["", "single", "ambiguous", "single"])
            self.assertEqual([e["event"] for e in events], ["arrival", "followup"])
            self.assertEqual(events[1]["outcome"], "unknown")
            self.assertEqual(len(self.writes), 1)

    def test_night_and_single_writer(self):
        self.clock.advance(hours=12)
        with self.open() as v:
            with self.assertRaises(ValueError):
                with self.open():
                    self.fail("allowed two writers")
            self.assertEqual(self.feed(v, [FACE] * 4)[0]["reason"], "night")
            self.assertFalse(self.writes)

    def test_one_extra_box_allows_recovery_only_before_the_deadline(self):
        multiple = Sample(quality="ambiguous")
        with self.open() as v:
            self.feed(v, [FACE] * 4)
            self.assertFalse(self.feed(v, [multiple]))
            self.assertEqual(displayed_quality(v, "ambiguous", "single"), "single")
            self.assertFalse(self.feed(v, [FACE] * 14))
            self.assertEqual(self.feed(v, [FACE])[0]["outcome"], "visible")
            self.feed(v, [CLEAR] * 14 + [FACE] * 4)
            self.assertFalse(self.feed(v, [FACE] * 15))
            self.assertEqual(self.feed(v, [multiple])[0]["outcome"], "unknown")
            self.assertFalse(self.feed(v, [FACE] * 20))

    def test_persistent_multiple_blocks_entry_and_cannot_become_positive(self):
        multiple = Sample(quality="ambiguous")
        with self.open() as v:
            self.assertFalse(self.feed(v, [multiple] * 10))
            self.assertFalse(self.writes)
            self.feed(v, [FACE] * 4)
            self.assertFalse(self.feed(v, [multiple, multiple]))
            self.assertEqual(self.feed(v, [multiple])[0]["outcome"], "unknown")
            self.assertFalse(self.feed(v, [FACE] * 20))
