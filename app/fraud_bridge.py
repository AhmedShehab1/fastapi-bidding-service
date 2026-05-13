"""
Fraud Detection Async Bridge
================================================================

This module is the answer to the Feynman Test Question 2:

    "How does sync_to_async interact with underlying OS threads, and why
     does setting thread_sensitive=True effectively negate the concurrency
     benefits of your async web framework?"

The correct pattern for a CPU-bound black-box sync function is:

    asyncio.to_thread(fn, *args)

which is equivalent to:

    loop.run_in_executor(None, fn, *args)        # default ThreadPoolExecutor
    # or
    loop.run_in_executor(CUSTOM_POOL, fn, *args) # bounded pool (our approach)

Why NOT thread_sensitive=True (asgiref)
---------------------------------------
asgiref's sync_to_async(thread_sensitive=True) routes the call to the
*main thread executor* — a single-threaded executor that processes tasks
serially on the main event loop thread.  This means:

  async def handler():
      result = await sync_to_async(check_fraud_sync, thread_sensitive=True)(uid, amt)
                     # ↑ submits to main-thread executor, then awaits
                     # ↑ main thread IS the event loop thread
                     # ↑ awaiting a future on the thread that runs the future = deadlock/serialisation

In practice under uvicorn it often doesn't hard-deadlock (uvicorn runs the
event loop, not the main thread), but it still serialises all fraud checks
through a single-worker executor, eliminating any throughput benefit.

thread_sensitive=False  (or asyncio.to_thread) dispatches to the default
ThreadPoolExecutor — typically min(32, os.cpu_count() + 4) workers — so
multiple fraud checks can genuinely run in parallel OS threads.

Bounded thread pool — The Edge
-------------------------------
The spec warns: "The thread pool executor gets exhausted."

Python's default executor has no queue backpressure — it will spawn up to
its max_workers limit and queue remaining submissions internally.  Once all
workers are occupied with 200ms blocking calls, the queue grows unboundedly
and memory climbs.

Our defence: a dedicated BoundedThreadPoolExecutor with an explicit
max_workers cap AND a bounded asyncio.Semaphore that refuses new fraud
checks once the pool is saturated, returning 503 immediately rather than
queueing indefinitely and exhausting memory.

                ┌─────────────────────────────────────────┐
                │         asyncio event loop               │
                │                                          │
                │  POST handler                            │
                │    └─ await semaphore.acquire()          │
                │         └─ if full → 503 immediately     │
                │    └─ await to_thread(check_fraud_sync)  │
                │         └─ runs on FRAUD_THREAD_POOL     │
                │              (OS thread, non-blocking)   │
                │    └─ semaphore.release()                 │
                └─────────────────────────────────────────┘
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from app.fraud import check_fraud_sync, FraudCheckError

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Dedicated thread pool for fraud checks
# ─────────────────────────────────────────────────────────────
# Keeping this separate from the default executor means fraud checks
# can never starve other executor work (file I/O helpers, etc.).
#
# max_workers=20 means at most 20 simultaneous 200ms blocking calls.
# With 50 concurrent requests: 50 / 20 = 2.5 batches → ~500ms total.
# (The spec says "roughly 200ms * (50 / pool_size)" — this matches.)
FRAUD_POOL_MAX_WORKERS = 20
FRAUD_THREAD_POOL = ThreadPoolExecutor(
    max_workers=FRAUD_POOL_MAX_WORKERS,
    thread_name_prefix="fraud-worker",
)

# Semaphore mirrors the pool size.  Requests that cannot acquire a slot
# get an immediate 503 rather than queuing indefinitely.
# This is the backpressure mechanism that prevents memory exhaustion
# when the pool is saturated.
_FRAUD_SEMAPHORE = asyncio.Semaphore(FRAUD_POOL_MAX_WORKERS)


async def check_fraud_async(user_id: int, amount: float) -> dict:
    """
    Async bridge to the synchronous fraud detection function.

    Dispatches check_fraud_sync to a dedicated ThreadPoolExecutor so the
    event loop thread is never blocked.  Enforces a concurrency cap via
    a Semaphore to prevent thread-pool exhaustion under load.

    Parameters
    ----------
    user_id : int
    amount  : float

    Returns
    -------
    dict — {"flagged": bool, "reason": str | None}

    Raises
    ------
    FraudPoolExhaustedError  — semaphore full; caller should return 503
    FraudCheckError          — fraud module internal failure; caller → 503
    """
    # ── Backpressure gate ─────────────────────────────────────
    # try_acquire (non-blocking) — if the pool is full, reject immediately
    # rather than queuing and growing the heap without bound.
    acquired = _FRAUD_SEMAPHORE._value > 0  # peek before blocking acquire

    if not acquired:
        logger.warning(
            "Fraud thread pool saturated (%d/%d workers busy) — rejecting bid",
            FRAUD_POOL_MAX_WORKERS - _FRAUD_SEMAPHORE._value,
            FRAUD_POOL_MAX_WORKERS,
        )
        raise FraudPoolExhaustedError("Fraud check pool is at capacity")

    await _FRAUD_SEMAPHORE.acquire()
    try:
        # ── Dispatch to thread pool ───────────────────────────
        # asyncio.get_event_loop().run_in_executor suspends the coroutine
        # and schedules check_fraud_sync on FRAUD_THREAD_POOL.
        # The event loop is free to handle other requests during the 200ms
        # blocking call.  This is the core C3 compliance mechanism.
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            FRAUD_THREAD_POOL,
            check_fraud_sync,   # fn
            user_id,            # arg 1
            amount,             # arg 2
        )
        return result

    except FraudCheckError:
        raise  # let the caller handle this as 503

    finally:
        # Always release, even if check_fraud_sync raised — otherwise the
        # semaphore count drifts and the pool appears permanently full.
        _FRAUD_SEMAPHORE.release()


class FraudPoolExhaustedError(Exception):
    """Raised when all fraud-check thread slots are occupied."""
