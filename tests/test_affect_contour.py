import runpy
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from kristina_brain import AI_COMPANION_PACK, AsyncSQLiteStateStore, BrainEngine, FixedClock, OrganismProjection
from kristina_brain.affect_contour import Frame, Step, replay
from kristina_brain.affect_shadow import Assessment, Episode, project
from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice

demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "roboparty_affect.py"))
BASE, START, scenarios = demo["BASE"], demo["START"], demo["scenarios"]


def run(*steps: Step) -> tuple[Frame, ...]:
    return replay(steps, scope="demo", observer="observer", recipient="visitor", start=START,
                  initial=BASE, baseline=BASE, profile=AI_COMPANION_PACK)


class ContourTests(unittest.TestCase):
    def test_same_event_different_initiative_and_independent_expression(self) -> None:
        data = scenarios()
        ready, held = data["curiosity"], data["overload"]
        self.assertEqual(ready.step, held.step)
        self.assertEqual(ready.without_stimulus.initiative.action, "none")
        self.assertEqual(ready.with_stimulus.initiative.action, "message")
        self.assertEqual(held.with_stimulus.initiative.reason, "wants_space")
        self.assertEqual(held.topics, ())
        self.assertIsNone(demo["demo_inputs"](held))
        self.assertIsNotNone(demo["demo_inputs"](ready))
        for frame in (ready, held):
            self.assertIsNone(frame.expression_inputs(speaking=False))
            self.assertIsNone(frame.expression_inputs(allow_expression=True, speaking=True))
            args = frame.expression_inputs(allow_expression=True, speaking=False)
            assert args is not None
            self.assertEqual(set(args), {"before", "after", "disclose", "applied", "speaking"})
            self.assertEqual(set(args["after"]), set(BASE))
            args["after"]["energy"] = 0
            self.assertGreater(frame.after["energy"], 0)

    def test_elapsed_time_is_not_a_facial_stimulus(self) -> None:
        data = scenarios()
        tense, later = data["overload"], data["pause"]
        self.assertNotEqual(tense.after, later.after)
        self.assertIsNone(later.expression_inputs(allow_expression=True, speaking=False))
        self.assertAlmostEqual((later.after["anxiety"] - BASE["anxiety"]) /
                               (tense.after["anxiety"] - BASE["anxiety"]), 0.88 ** 6)
        self.assertEqual(later.without_stimulus, later.with_stimulus)

    def test_mixed_roles_and_replay_equivalence(self) -> None:
        data = scenarios()
        mixed = data["mixed"].step
        extra = (Assessment("anger", 1, "visitor"), Assessment(None, None, "observer"))
        event = replace(mixed.episode, parts=mixed.episode.parts + extra)
        x = replace(mixed, episode=event)
        y = replace(data["curiosity"].step, episode=replace(data["curiosity"].step.episode,
                                                          at=START + timedelta(hours=2)))
        one, two = run(y, x, x)
        self.assertEqual(one.after, data["mixed"].after)
        self.assertAlmostEqual(one.after["anxiety"] - BASE["anxiety"], 0.04)
        self.assertAlmostEqual(one.after["happiness"] - BASE["happiness"], 0.03)
        self.assertEqual(len(one.directed), 2)
        self.assertEqual(two.directed, ())
        projected = project((event, y.episode), scope="demo", observer="observer", start=START,
                            end=y.episode.at, initial=BASE, baseline=BASE)
        for axis in BASE:
            self.assertAlmostEqual(two.after[axis], projected.state[axis])

    def test_modes_change_policy_without_inventing_reactions(self) -> None:
        step = scenarios()["curiosity"].step
        modes = OrganismProjection(0, 0, 0, 0.55, {}, ())
        plain, = run(step)
        biased, = run(replace(step, modes=modes))
        self.assertEqual(plain.after, biased.after)
        self.assertNotEqual(plain.with_stimulus.initiative.reason, "wants_space")
        self.assertEqual(biased.with_stimulus.initiative.reason, "wants_space")

    def test_no_inference_from_a_reply_or_an_unavailable_topic(self) -> None:
        step = scenarios()["mixed"].step
        private = Observation("demo", "mixed", "private", opportunity=False, replied=True)
        public = Observation("demo", "mixed", "public", opportunity=True, choice="share", delivered=False)
        choice = Choice("demo", "mixed", "visitor", True, True, True, private, public)
        unavailable, = run(replace(step, choice=choice))
        self.assertIsNone(choice.boundary)
        direct = replace(choice, private=replace(private, opportunity=True, choice="withhold"))
        documented, = run(replace(step, choice=direct))
        self.assertTrue(direct.boundary)
        self.assertEqual([w.status for w in documented.topics], ["withheld", "shared"])
        self.assertEqual(documented.with_stimulus, unavailable.with_stimulus)
        self.assertEqual(documented.after, unavailable.after)
        with self.assertRaises(ValueError):
            run(replace(step, choice=replace(choice, recipient="another")))
        with self.assertRaises(ValueError):
            run(step, replace(step, choice=choice))
        with self.assertRaises(ValueError):
            run(replace(step, episode=replace(step.episode, scope="another")))


class EvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_join_real_tick_reject_stale_foreign_and_untraced_rows(self) -> None:
        engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), profile=AI_COMPANION_PACK, clock=FixedClock(START))
        await engine.start()
        try:
            with self.assertRaises(ValueError):
                await engine.heartbeat_tick("demo", trace_event_id="one")
            payload = await engine.heartbeat_tick("demo", trace_silence=True, trace_event_id="one")
        finally:
            await engine.shutdown()
        frame, = run(Step(Episode("demo", "one", START, ()), 0))
        observed = frame.observe(payload)
        self.assertEqual(observed.state, BASE)
        self.assertEqual(observed.desires, payload["silence_trace"]["desires"])
        self.assertFalse(observed.gate.conflict)
        trace = payload["silence_trace"]
        for wrong in (dict(payload, scope_id="other"), {}, dict(payload, silence_trace=dict(trace, event_id="two")),
                      dict(payload, silence_trace=dict(trace, at=(START + timedelta(seconds=1)).isoformat()))):
            with self.assertRaises(ValueError):
                frame.observe(wrong)
        night = dict(payload, silence_reason="quiet_hours", silence_trace=dict(trace, path="prior_gate", desires=None))
        self.assertIsNone(frame.observe(night).desires)
        self.assertIsNone(frame.observe(night).gate.conflict)
