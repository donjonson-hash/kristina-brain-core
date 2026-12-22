import json
import unittest
from dataclasses import asdict

from kristina_brain.appraisal import Appraisal, ReactionEvidence


class AppraisalCaptureTests(unittest.TestCase):
    def test_capture_precedes_alias_and_rounding_and_excludes_dialogue(self) -> None:
        raw = """<think>{"reaction":"anger"}</think>
        ```json
        {"reaction":" JoY ", "intensity":0.712345, "dialogue":{"private":"note"},
         "topic":"morning", "detected_timezone":"Asia/Colombo"}
        ```"""
        live, evidence = Appraisal.parse_with_evidence(raw, "private message")
        self.assertEqual(live, Appraisal.parse(raw, "private message"))
        self.assertEqual((live.reaction, live.intensity), ("warmth", 0.7123))
        self.assertEqual(live.source_quote, "private message")
        self.assertEqual(live.dialogue, {"private": "note"})
        self.assertEqual(asdict(evidence), {"raw": "JoY", "intensity": 0.712345})

    def test_live_neutral_has_distinct_sources(self) -> None:
        for payload, expected in (
            ({}, None),
            ({"reaction": "neutral"}, "neutral"),
            ({"reaction": "calm"}, "calm"),
            ({"reaction": "wistful"}, "wistful"),
        ):
            with self.subTest(payload=payload):
                live, evidence = Appraisal.parse_with_evidence(json.dumps(payload), "")
                self.assertEqual((live.reaction, live.intensity), ("neutral", 0.4))
                self.assertEqual(evidence, ReactionEvidence(expected, None))

    def test_rejects_free_text_without_truncation_or_stringification(self) -> None:
        for label in (None, True, 123, ["joy"], "", "joy and worry", "joy\nnote", "a@b", "x" * 33):
            with self.subTest(label=label):
                raw = json.dumps({"reaction": label, "intensity": 0})
                live, evidence = Appraisal.parse_with_evidence(raw, "")
                self.assertEqual(live, Appraisal.parse(raw, ""))
                self.assertEqual(evidence, ReactionEvidence(None, 0.0))

    def test_strength_is_never_inferred_from_live_coercion_or_clipping(self) -> None:
        for value in (True, False, "0.7", -0.00001, 1.001, float("nan"), float("inf")):
            with self.subTest(value=value):
                raw = json.dumps({"reaction": "fear", "intensity": value})
                live, evidence = Appraisal.parse_with_evidence(raw, "")
                self.assertEqual(live, Appraisal.parse(raw, ""))
                self.assertEqual(evidence, ReactionEvidence("fear", None))

    def test_capture_preserves_parse_errors(self) -> None:
        for raw in ("invalid", "[]", '{"intensity":"oops"}', '{"intensity":null}'):
            with self.subTest(raw=raw):
                with self.assertRaises((ValueError, TypeError)) as error:
                    Appraisal.parse(raw, "")
                with self.assertRaises(type(error.exception)):
                    Appraisal.parse_with_evidence(raw, "")
