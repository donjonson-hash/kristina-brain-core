from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from kristina_brain.autonomous.experiment34 import study
from kristina_brain.autonomous.face34 import DIM, identify
from kristina_brain.autonomous.mock import Region, Sample
from kristina_brain.autonomous.people34 import (
    SAMPLES,
    forget,
    profiles,
    register,
    session,
    storage,
)
from kristina_brain.autonomous.vision33 import journal
from kristina_brain.clock import FixedClock

FACE, EMPTY = Sample(Region.CENTER, "single"), Sample(quality="no_detection")
A = [1.] + [0.] * (DIM - 1)
B = [0., 1.] + [0.] * (DIM - 2)


class PeopleTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "people.db"
        self.clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
        self.t = 0
        self.writes = []
        with storage(self.path) as db:
            self.a = register(db, "Анна", [A] * SAMPLES)
            self.b = register(db, "Борис", [B] * SAMPLES)

    def signal(self, text):
        self.writes.append(text)
        return "simulated"

    def feed(self, v, who, n=5, sample=FACE):
        result = []
        for _ in range(n):
            self.t += .2
            self.clock.advance(seconds=.2)
            result.extend(v.feed(sample, self.t, who))
        return result

    def test_independent_memory_and_cooldown_invert_after_swap(self):
        rows = study()
        self.assertEqual([r["decision"] for r in rows], ["greet", "greet", "greet", "quiet",
                                                        "greet", "greet", "quiet", "greet"])
        for row in rows:
            self.assertEqual(row["elapsed"], 120 if row["previous"] else None)
        self.assertEqual(rows[2]["effective"], rows[7]["effective"])
        self.assertEqual(rows[3]["effective"], rows[6]["effective"])

    def test_no_borrowed_identity_on_flicker_unknown_or_handover(self):
        with storage(self.path) as db, session(db, 0, clock=self.clock, signal=self.signal) as v:
            for who in [None, "unregistered", self.a, self.b] * 5:
                self.assertEqual(self.feed(v, who, 2), [])
            self.assertFalse(self.writes)
            self.assertEqual(self.feed(v, self.a)[0]["name"], "Анна")
            self.assertEqual(self.feed(v, self.b, 18)[0]["event"], "change")
            self.assertEqual(len(self.writes), 1)
            self.assertEqual(tuple(db.execute("SELECT person,outcome,closure FROM encounters").fetchone()),
                             (self.a, "unknown", "interrupted"))
            self.feed(v, None, 16, EMPTY)
            event = self.feed(v, self.b)[0]
            self.assertEqual((event["previous"], event["decision"]), (0, "greet"))
            self.assertEqual(self.feed(v, None, 20)[0]["outcome"], "unknown")

    def test_only_recognized_returns_train_and_cooldown_survives_restart(self):
        with storage(self.path) as db, session(db, 0, clock=self.clock, signal=self.signal) as v:
            self.feed(v, self.a, 30)
            self.feed(v, None, 17, EMPTY)
        with storage(self.path) as db, session(db, 0, clock=self.clock, signal=self.signal) as v:
            self.assertFalse(self.feed(v, None, 25))
            entry = self.feed(v, self.a)[0]
            self.assertEqual(entry["reason"], "cooldown")
            self.assertEqual(entry["previous"], 1)
            self.assertAlmostEqual(entry["prior"]["effective"], .70833334)
            self.assertEqual(len(self.writes), 1)

    def test_no_replay_after_crash_even_for_different_person(self):
        def fail(text):
            raise BrokenPipeError()
        with self.assertRaises(BrokenPipeError), storage(self.path) as db:
            with session(db, 0, clock=self.clock, signal=fail) as v:
                self.feed(v, self.a)
        with storage(self.path) as db, session(db, 0, clock=self.clock, signal=self.signal) as v:
            self.assertFalse(self.feed(v, self.b, 30))
            self.assertEqual(db.execute("SELECT receipt FROM encounters").fetchone()[0], "pending")
            self.assertFalse(self.writes)

    def test_forget_cascades_and_name_reuse_starts_empty(self):
        with storage(self.path) as db:
            with session(db, 0, clock=self.clock, signal=self.signal) as v:
                self.feed(v, self.a, 30)
                self.feed(v, None, 18, EMPTY)
                self.feed(v, self.b, 30)
                self.feed(v, None, 18, EMPTY)
            for name, vectors in [("анна", [A]*6), ("Копия", [A]*6), ("Смесь", [A,B]*3)]:
                with self.assertRaises(ValueError):
                    register(db, name, vectors)
            forget(db, "АННА")
            self.assertEqual(db.execute("SELECT count(*) FROM encounters").fetchone()[0], 1)
            self.assertIsNone(identify(A, profiles(db)))
            self.assertEqual(identify(B, profiles(db)), self.b)
            fresh = register(db, "Анна", [A]*SAMPLES)
            self.assertNotEqual(fresh, self.a)
            with session(db, 0, clock=self.clock, signal=self.signal) as v:
                self.assertEqual(self.feed(v, fresh)[0]["previous"], 0)

    def test_anonymous_database_cannot_be_relabelled(self):
        path = self.path.with_name("vision.db")
        with journal(path, 0, clock=self.clock, signal=self.signal) as v:
            v.feed(FACE, 0)
            v.feed(FACE, .4)
            v.feed(FACE, .8)
        before = path.read_bytes()
        with self.assertRaises(ValueError), storage(path):
            self.fail("opened anonymous journal")
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError), journal(self.path, 0, signal=self.signal):
            self.fail("opened profiles in anonymous mode")
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
