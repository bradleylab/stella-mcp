"""Bound blocking work within the server's asyncio loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import TypeVar

WORKERS = 2
MAX_WAITING = 8
_T = TypeVar("_T")
_stop: ContextVar[Callable[[], bool] | None] = ContextVar("job_stopped", default=None)


class JobStopped(BaseException):
    """Leave an optimizer without treating cancellation as a failed evaluation."""


class QueueFull(ValueError):
    pass


def checkpoint() -> None:
    stopped = _stop.get()
    if stopped and stopped():
        raise JobStopped


class Jobs:
    def __init__(self) -> None:
        self._slots = asyncio.Semaphore(WORKERS)
        self._waiting = 0
        # Serialize identity checks and replacements across workspaces.
        self.publication_lock = asyncio.Lock()

    @asynccontextmanager
    async def admit(self, lock: asyncio.Lock | None):
        # Count requests waiting on the same workspace as well as on the pool.
        if self._waiting >= MAX_WAITING and (self._slots.locked() or (lock and lock.locked())):
            raise QueueFull(
                f"Queue full ({MAX_WAITING} waiting); finish or cancel an existing job."
            )
        self._waiting += 1
        acquired = False
        try:
            try:
                if lock:
                    await lock.acquire()
                    acquired = True
                await self._slots.acquire()
            finally:
                self._waiting -= 1
            try:
                yield
            finally:
                self._slots.release()
        finally:
            if acquired:
                lock.release()


async def compute(work: Callable[[], _T], expired: Callable[[], bool]) -> _T:
    """Retain the slot and workspace until an uninterruptible backend has returned."""
    cancelled = threading.Event()

    def invoke():
        checkpoint()
        return work()

    token = _stop.set(lambda: cancelled.is_set() or expired())
    try:
        task = asyncio.create_task(asyncio.to_thread(invoke))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            await _finish(task)
            if not task.cancelled():
                task.exception()
            raise
    finally:
        _stop.reset(token)


async def _finish(task: asyncio.Task) -> None:
    # AnyIO can deliver the same cancellation at every await.
    from anyio import CancelScope

    with CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except (JobStopped, Exception):
                break


async def commit(publish: Callable[[], None]) -> None:
    task = asyncio.create_task(asyncio.to_thread(publish))
    await _finish(task)
    task.result()
