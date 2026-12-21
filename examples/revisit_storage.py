"""Synthetic host demonstration only. Reopen the journal and verify the original separately."""
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain.private_expression import Intent
from kristina_brain.private_revisit import NoteKey, RevisitLog


def demo(root: Path) -> None:
    journal = root / "events.sqlite"
    source = root / "note.txt"
    original = "Мне нравится открывать город без карты."
    note = NoteKey("sandbox", "private", "writer", "page1")
    intent = Intent(note.scope, "write1", express="yes", share="no")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    with source.open("x", encoding="utf-8") as file:
        file.write(original)
    with closing(RevisitLog(journal)) as log:
        log.saved(note, intent, start, "stored1")

    for i, appraisal in enumerate(("keep", "qualify"), 1):
        now = start + timedelta(days=90*i)
        with closing(RevisitLog(journal)) as log:
            log.select(note, f"choice{i}", now, saved=intent.event_id, trigger="prompt")
            if source.read_text(encoding="utf-8") != original:
                raise ValueError("source changed")
            log.access(note, f"open{i}", now, selection=f"choice{i}", receipt=f"receipt{i}")
            log.assess(note, f"view{i}", now, opened=f"open{i}", appraisal=appraisal)

    with closing(RevisitLog(journal)) as log:
        rows = log.history(note)
        assert [r.code for r in rows if r.stage == "assessed"] == ["keep", "qualify"]
        assert source.read_text(encoding="utf-8") == original
        print("SYNTHETIC | saved=1 | prompted_opens=2 | appraisals=keep,qualify | original=unchanged")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        demo(Path(tmp))
