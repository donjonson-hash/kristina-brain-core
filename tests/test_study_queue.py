"""One durable, isolated result per local hour, even with two callers or a failed job."""
import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest

from kristina_brain.autonomous import study_queue as queue


async def test_reentry_failure_recovery_and_deadline(tmp_path):
    assert len(set(queue.SERIES)) == len(queue.SERIES) == 32
    now = queue.END - timedelta(hours=2)
    started, release = asyncio.Event(), asyncio.Event()

    async def training(directory, pattern):
        (directory / "learning.db").write_bytes(b"private")
        started.set()
        await release.wait()
        return dict(pattern=pattern, history=[dict(effective=0.5)] * 5,
                    probes=[dict(curiosity=x, outcome="declined") for x in queue.LEVELS])

    with patch.object(queue, "train", side_effect=RuntimeError("failed")):
        with pytest.raises(RuntimeError, match="failed"):
            await queue.advance(tmp_path, now)
    assert not queue.records(tmp_path)
    with patch.object(queue, "train", side_effect=training):
        writer = asyncio.create_task(queue.advance(tmp_path, now))
        await asyncio.wait_for(started.wait(), timeout=3)
        try:
            assert (await queue.advance(tmp_path, now))["status"] == "busy"
            assert not queue.records(tmp_path)
        finally:
            release.set()
        assert (await writer)["completed"] == 1
        assert (await queue.advance(tmp_path, now + timedelta(minutes=10)))["status"] == "already_run"
        assert (await queue.advance(tmp_path, now + timedelta(hours=1)))["completed"] == 2
    assert len(queue.records(tmp_path)) == 2
    assert "2 из 32" in (tmp_path / "index.html").read_text()
    with patch.object(queue, "train", new_callable=AsyncMock) as run:
        assert (await queue.advance(tmp_path, queue.END))["status"] == "expired"
        run.assert_not_awaited()
