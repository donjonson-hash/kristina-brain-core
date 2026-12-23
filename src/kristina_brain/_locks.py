"""Per-scope locks shared by ingest and standalone component operations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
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
        self._queued = 0

    @property
    def idle(self) -> bool:
        """No owner and no queue, including a task already woken but not yet running."""
        return not self.locked() and self._queued == 0

    async def acquire(self) -> Literal[True]:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("TaskLock requires an asyncio task")
        if self._owner is not task:
            self._queued += 1
            try:
                await super().acquire()
            finally:
                self._queued -= 1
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


def drop_idle(locks: dict[str, TaskLock], scope_id: str) -> None:
    """Forget a scope's lock unless a task still depends on this very object."""
    lock = locks.get(scope_id)
    if lock is not None and lock.idle:
        del locks[scope_id]


class ScopeGate:
    """Any number of operations may use a scope together. Erasing it needs the scope alone.

    An operation spans several transactions and possibly a model call, so component
    locks cannot cover it. A waiting erasure holds back new operations but lets the
    ones already admitted finish, including their nested calls from the same task.
    """

    def __init__(self) -> None:
        self._users: dict[str, dict[asyncio.Task[Any], int]] = {}
        self._closed: dict[str, asyncio.Task[Any]] = {}
        self._waiters: set[asyncio.Future[None]] = set()

    @staticmethod
    def _task() -> asyncio.Task[Any]:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("ScopeGate requires an asyncio task")
        return task

    async def _until(self, ready: Callable[[], bool]) -> None:
        while not ready():
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._waiters.add(waiter)
            try:
                await waiter
            finally:
                self._waiters.discard(waiter)

    def _changed(self) -> None:
        for waiter in self._waiters:
            if not waiter.done():
                waiter.set_result(None)

    @asynccontextmanager
    async def use(self, *scopes: str) -> AsyncIterator[None]:
        task, keys = self._task(), set(scopes)
        # Wait for all scopes before holding any of them.
        await self._until(lambda: all(k not in self._closed or task in self._users.get(k, ()) for k in keys))
        for key in keys:
            users = self._users.setdefault(key, {})
            users[task] = users.get(task, 0) + 1
        try:
            yield
        finally:
            for key in keys:
                users = self._users[key]
                users[task] -= 1
                if not users[task]:
                    del users[task]
                if not users:
                    del self._users[key]
            self._changed()

    @asynccontextmanager
    async def close(self, scope: str) -> AsyncIterator[None]:
        task = self._task()
        if task in self._users.get(scope, ()):
            raise RuntimeError("cannot erase a scope from inside an operation that uses it")
        await self._until(lambda: scope not in self._closed)
        self._closed[scope] = task
        try:
            await self._until(lambda: scope not in self._users)
            yield
        finally:
            del self._closed[scope]
            self._changed()
