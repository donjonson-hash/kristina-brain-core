"""Per-scope locks shared by ingest and standalone component operations."""

from __future__ import annotations

import asyncio
from typing import Any, Literal


class TaskLock(asyncio.Lock):
    """Allow a task to call a component while already holding its scope lock.

    Ownership follows the actual task, never a context copied into a child task.
    The underlying asyncio lock handles queued waiters and their cancellation.
    """

    def __init__(self) -> None:
        super().__init__()
        self._owner: asyncio.Task[Any] | None = None
        self._depth = 0

    async def acquire(self) -> Literal[True]:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("TaskLock requires an asyncio task")
        if self._owner is not task:
            await super().acquire()
            self._owner = task
        self._depth += 1
        return True

    def release(self) -> None:
        if self._owner is None or self._owner is not asyncio.current_task():
            raise RuntimeError("Only the owning task can release TaskLock")
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
            super().release()
