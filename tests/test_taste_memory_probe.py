"""Test what the reader sees, independently of the order used to score it."""
import json
from pathlib import Path

import pytest


def test_visible_records_point_to_canonical_choices_in_both_orders(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from context_cards import FEATURES, TEST
    from context_taste_probe import read
    from memory_cards import ALTERNATIVES, cards, layout, snapshot

    archive = {(int(r.subject), r.axis, r.fixed): r.votes[:2] for r in read(TEST)}
    frozen = snapshot()
    for stage, phrases in (("day", FEATURES), ("word", ALTERNATIVES)):
        for repeat in (0, 1):
            def lines(source, stage=stage, repeat=repeat):
                return [line for line in cards(stage, source, repeat, frozen).splitlines() if line.startswith("(")]

            visible = lines("self")
            assert visible == lines("mark")
            for line, hidden, (s, axis, fixed, _) in zip(visible, lines("hidden"), layout(repeat), strict=True):
                assert hidden == "(—)" + line[3:]
                a, b = archive[s, axis, fixed]
                if a is None or a != b:
                    assert line == hidden
                else:
                    assert line[1] in "12"
                    assert f"{line[1]}) {phrases[axis][a]}" in line


def test_replay_reproduces_all_paired_counts_and_keeps_missing_records_separate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from taste_memory_probe import DATA, analyze

    answers = json.loads((DATA / "2026-12-20-taste-memory-answers.json").read_text(encoding="utf-8"))
    frozen = json.loads((DATA / "2026-12-20-taste-memory.json").read_text(encoding="utf-8"))
    assert analyze(answers) == frozen
    for counts in frozen["without_record"].values():
        assert set(counts) <= {"decisive", "unstable", "tie"}
    with pytest.raises(ValueError):
        analyze({**answers, "word_self": answers["word_self"][:1]})
    with pytest.raises(ValueError):
        analyze({**answers, "day_hidden": ["1" * 72, "2" * 72]})
