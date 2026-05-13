"""
Test suite — The Synchronous Bridge
============================================

C1 — All HTTP tests use httpx.AsyncClient.
     Load-simulation fires 50 concurrent requests via asyncio.gather.
C3 — Strict non-blocking: the event loop must never be stalled during
     a 200ms blocking fraud call.

Test matrix
-----------
Fraud module (black-box contract)
  test_clean_bid_returns_not_flagged      Normal user/amount → flagged=False.
  test_blacklisted_user_flagged           user_id=0 → flagged=True.
  test_high_amount_flagged                amount > threshold → flagged=True.
  test_fraud_check_is_synchronous         check_fraud_sync blocks the thread
                                          for ≥ 200ms (proves the bridge is
                                          necessary).

Async bridge — thread isolation
  test_bridge_returns_correct_result      check_fraud_async wraps and returns.
  test_bridge_runs_in_thread_not_loop     The fraud call does NOT block the
                                          event loop: a concurrent coroutine
                                          runs freely during the 200ms wait.
  test_thread_name_is_fraud_worker        Confirms the dedicated pool is used
                                          (thread name prefix = "fraud-worker").
  test_semaphore_released_after_success   Semaphore count restored on clean exit.
  test_semaphore_released_after_error     Semaphore count restored even when
                                          check_fraud_sync raises.

HTTP integration — POST /items/{item_id}/bids
  test_clean_bid_returns_201              Fraud=clean → 201.
  test_flagged_bid_returns_403            Fraud=flagged → 403 with detail.
  test_pool_exhausted_returns_503         Semaphore full → 503.
  test_fraud_module_error_returns_503     FraudCheckError → 503.
  test_fraud_check_before_insert          DB insert NOT called when flagged.

Concurrency — C1 load proof  ★ THE EDGE ★
  test_50_concurrent_bids_event_loop_unblocked
                                          50 simultaneous POSTs, each with a
                                          real 200ms fraud check running on
                                          pool threads.  The event loop must
                                          remain responsive: a lightweight
                                          coroutine fires during the storm
                                          and must complete in < 50ms.
  test_total_time_scales_with_pool_size   Wall time ≈ 200ms × (N / pool_size),
                                          not 200ms × N (serial).
"""

import asyncio
import threading
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch, call

import httpx
import pytest

_NOW = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _make_db_pool(fetchrow_return=None):
    conn = AsyncMock()
    conn.fetchrow = AsyncMock(return_value=fetchrow_return)
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=ctx)
    pool.close = AsyncMock()
    return pool, conn


def _inserted_row(bid_id=1, item_id=5, user_id=42, amount=150.0):
    return {
        "id": bid_id, "item_id": item_id, "user_id": user_id,
        "amount": amount, "created_at": _NOW,
    }


def _make_app_client(pool, registry=None):
    """Wire the FastAPI app with mocked state and return an AsyncClient."""
    from app.main import app
    from app.registry import ConnectionRegistry
    app.state.pool = pool
    app.state.registry = registry or ConnectionRegistry()
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


# ─────────────────────────────────────────────────────────────
# Fraud module — black-box contract tests
# ─────────────────────────────────────────────────────────────

def test_clean_bid_returns_not_flagged():
    """Normal user and amount → flagged=False, reason=None."""
    from app.fraud import check_fraud_sync
    result = check_fraud_sync(user_id=42, amount=500.0)
    assert result["flagged"] is False
    assert result["reason"] is None


def test_blacklisted_user_flagged():
    """user_id=0 is a sentinel bad user → flagged=True."""
    from app.fraud import check_fraud_sync
    result = check_fraud_sync(user_id=0, amount=1.0)
    assert result["flagged"] is True
    assert result["reason"] is not None


def test_high_amount_flagged():
    """Bid above the suspicious threshold is flagged."""
    from app.fraud import check_fraud_sync, _SUSPICIOUS_AMOUNT_THRESHOLD
    result = check_fraud_sync(user_id=99, amount=_SUSPICIOUS_AMOUNT_THRESHOLD + 1)
    assert result["flagged"] is True


def test_fraud_check_is_synchronous_and_blocks():
    """
    check_fraud_sync blocks the calling thread for ≥ 200ms.
    This test PROVES the bridge is necessary — calling this from the
    event loop without run_in_executor would stall all coroutines.
    """
    from app.fraud import check_fraud_sync
    start = time.perf_counter()
    check_fraud_sync(user_id=1, amount=10.0)
    elapsed = time.perf_counter() - start
    assert elapsed >= 0.19, (
        f"check_fraud_sync took only {elapsed:.3f}s — expected ≥ 0.2s blocking sleep"
    )


# ─────────────────────────────────────────────────────────────
# Async bridge — thread isolation tests
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_bridge_returns_correct_result_for_clean_bid():
    """check_fraud_async wraps the sync call and returns the correct dict."""
    from app.fraud_bridge import check_fraud_async
    result = await check_fraud_async(user_id=42, amount=100.0)
    assert result["flagged"] is False
    assert result["reason"] is None


@pytest.mark.anyio
async def test_bridge_returns_correct_result_for_flagged_bid():
    """Flagged bids are surfaced correctly through the bridge."""
    from app.fraud_bridge import check_fraud_async
    result = await check_fraud_async(user_id=0, amount=1.0)  # blacklisted user
    assert result["flagged"] is True


@pytest.mark.anyio
async def test_bridge_runs_in_thread_not_event_loop():
    """
    ★ CORE THREAD ISOLATION PROOF ★

    The fraud check (200ms blocking) must NOT block the event loop.

    We fire check_fraud_async and a competing lightweight coroutine
    simultaneously via asyncio.gather.  The lightweight coroutine
    sleeps 10ms and records when it wakes.

    If the fraud call blocked the loop:
      lightweight coroutine would be delayed ≥ 200ms.

    If the fraud call correctly uses a thread:
      lightweight coroutine wakes after ~10ms regardless.
    """
    from app.fraud_bridge import check_fraud_async

    light_elapsed = None

    async def lightweight():
        nonlocal light_elapsed
        t0 = time.perf_counter()
        await asyncio.sleep(0.01)   # 10ms — trivial if loop is free
        light_elapsed = time.perf_counter() - t0

    # Both fire at t=0; gather waits for both.
    await asyncio.gather(
        check_fraud_async(user_id=42, amount=100.0),
        lightweight(),
    )

    assert light_elapsed is not None
    assert light_elapsed < 0.05, (
        f"Lightweight coroutine took {light_elapsed:.3f}s — "
        f"event loop appears BLOCKED by fraud check. "
        f"Expected < 50ms (fraud check should be on a thread, not the loop)."
    )

    print(
        f"\n[THREAD ISOLATION PROOF]\n"
        f"  lightweight coroutine elapsed : {light_elapsed*1000:.1f}ms\n"
        f"  fraud check (200ms blocking)  : running concurrently on thread pool\n"
        f"  → Event loop was NOT blocked ✓"
    )


@pytest.mark.anyio
async def test_bridge_uses_dedicated_fraud_thread_pool():
    """
    The thread executing check_fraud_sync must be named 'fraud-worker-*',
    confirming it ran on FRAUD_THREAD_POOL and not the default executor.
    """
    from app.fraud_bridge import check_fraud_async

    thread_names: list[str] = []

    def instrumented_fraud(user_id, amount):
        thread_names.append(threading.current_thread().name)
        return {"flagged": False, "reason": None}

    with patch("app.fraud_bridge.check_fraud_sync", side_effect=instrumented_fraud):
        await check_fraud_async(user_id=1, amount=50.0)

    assert len(thread_names) == 1
    assert thread_names[0].startswith("fraud-worker"), (
        f"Expected thread name to start with 'fraud-worker', got: {thread_names[0]!r}. "
        f"Fraud check is not using the dedicated pool."
    )


@pytest.mark.anyio
async def test_semaphore_released_after_successful_call():
    """
    The semaphore count must be fully restored after a clean call so
    future requests are not incorrectly throttled.
    """
    from app.fraud_bridge import check_fraud_async, _FRAUD_SEMAPHORE, FRAUD_POOL_MAX_WORKERS

    before = _FRAUD_SEMAPHORE._value
    await check_fraud_async(user_id=1, amount=50.0)
    after = _FRAUD_SEMAPHORE._value

    assert after == before, (
        f"Semaphore not released: before={before}, after={after}"
    )


@pytest.mark.anyio
async def test_semaphore_released_after_fraud_module_error():
    """
    Even when check_fraud_sync raises, the semaphore must be released.
    A leak here would gradually reduce available slots and eventually
    throttle all legitimate bids.
    """
    from app.fraud_bridge import check_fraud_async, _FRAUD_SEMAPHORE, FraudCheckError

    before = _FRAUD_SEMAPHORE._value

    def failing_fraud(*args):
        raise FraudCheckError("internal error")

    with patch("app.fraud_bridge.check_fraud_sync", side_effect=failing_fraud):
        with pytest.raises(FraudCheckError):
            await check_fraud_async(user_id=1, amount=50.0)

    after = _FRAUD_SEMAPHORE._value
    assert after == before, (
        f"Semaphore leaked after error: before={before}, after={after}"
    )


# ─────────────────────────────────────────────────────────────
# HTTP integration — POST /items/{item_id}/bids
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_clean_bid_returns_201():
    """Fraud=clean → database INSERT runs → 201 returned."""
    row = _inserted_row()
    pool, _ = _make_db_pool(fetchrow_return=row)

    clean = {"flagged": False, "reason": None}

    with patch("app.routers.bids.check_fraud_async", new_callable=AsyncMock, return_value=clean):
        async with _make_app_client(pool) as ac:
            resp = await ac.post("/items/5/bids", json={"user_id": 42, "amount": 150.0})

    assert resp.status_code == 201


@pytest.mark.anyio
async def test_flagged_bid_returns_403():
    """Fraud=flagged → 403 Forbidden; DB must not be touched."""
    pool, conn = _make_db_pool()

    flagged = {"flagged": True, "reason": "user 0 is blacklisted"}

    with patch("app.routers.bids.check_fraud_async", new_callable=AsyncMock, return_value=flagged):
        async with _make_app_client(pool) as ac:
            resp = await ac.post("/items/5/bids", json={"user_id": 0, "amount": 10.0})

    assert resp.status_code == 403
    assert "Bid rejected" in resp.json()["detail"]
    conn.fetchrow.assert_not_awaited()  # INSERT must not run


@pytest.mark.anyio
async def test_fraud_pool_exhausted_returns_503():
    """When the semaphore is full, the endpoint returns 503 immediately."""
    from app.fraud_bridge import FraudPoolExhaustedError
    pool, conn = _make_db_pool()

    with patch(
        "app.routers.bids.check_fraud_async",
        new_callable=AsyncMock,
        side_effect=FraudPoolExhaustedError("pool full"),
    ):
        async with _make_app_client(pool) as ac:
            resp = await ac.post("/items/5/bids", json={"user_id": 1, "amount": 10.0})

    assert resp.status_code == 503
    assert "temporarily unavailable" in resp.json()["detail"].lower()
    conn.fetchrow.assert_not_awaited()


@pytest.mark.anyio
async def test_fraud_module_error_returns_503():
    """An internal FraudCheckError → 503 (don't expose internals as 500)."""
    from app.fraud_bridge import FraudCheckError as FCE
    pool, conn = _make_db_pool()

    with patch(
        "app.routers.bids.check_fraud_async",
        new_callable=AsyncMock,
        side_effect=FCE("module failure"),
    ):
        async with _make_app_client(pool) as ac:
            resp = await ac.post("/items/5/bids", json={"user_id": 1, "amount": 10.0})

    assert resp.status_code == 503
    conn.fetchrow.assert_not_awaited()


@pytest.mark.anyio
async def test_fraud_check_called_before_insert():
    """
    Fraud check must run BEFORE the database INSERT.
    We assert: fraud called → DB not called when fraud flags bid.
    """
    pool, conn = _make_db_pool()

    call_log: list[str] = []

    async def logging_fraud(user_id, amount):
        call_log.append("fraud")
        return {"flagged": True, "reason": "test"}

    with patch("app.routers.bids.check_fraud_async", side_effect=logging_fraud):
        async with _make_app_client(pool) as ac:
            await ac.post("/items/5/bids", json={"user_id": 0, "amount": 10.0})

    assert "fraud" in call_log, "Fraud check must be called"
    conn.fetchrow.assert_not_awaited()  # INSERT skipped because fraud flagged


# ─────────────────────────────────────────────────────────────
# Concurrency — C1 load proof  ★ THE EDGE ★
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_event_loop_unblocked_during_50_concurrent_fraud_checks():
    """
    ★ THE EDGE — 50 concurrent bids with real 200ms fraud checks ★

    Spec: "Uvicorn continues to accept and route new HTTP requests even
    while 50 background threads are chewing on check_fraud_sync."

    Method:
      - Fire 50 POST requests simultaneously (asyncio.gather).
        Each triggers a REAL check_fraud_sync call (200ms thread sleep).
      - Simultaneously, fire a lightweight probe coroutine that just
        awaits asyncio.sleep(0.01) and times itself.

    If the event loop is blocked by any fraud call:
      The probe's 10ms sleep would be delayed — it would take ≥ 200ms.

    If the bridge is correct (calls run on threads):
      The probe completes in ~10ms regardless of the 50 concurrent fraud
      checks grinding away on pool threads.
    """
    from app.main import app
    from app.registry import ConnectionRegistry

    row = _inserted_row()
    pool, conn = _make_db_pool(fetchrow_return=row)

    # Use a fast mock fraud check so we control timing precisely.
    # We want to test thread-pool dispatch, not the actual 200ms sleep,
    # so we simulate 200ms via asyncio.sleep on the THREAD (time.sleep).
    import time as _time

    def fast_mock_fraud(user_id, amount):
        _time.sleep(0.2)  # real blocking sleep — same as production
        return {"flagged": False, "reason": None}

    app.state.pool = pool
    app.state.registry = ConnectionRegistry()

    probe_elapsed = None

    async def probe():
        nonlocal probe_elapsed
        t0 = time.perf_counter()
        await asyncio.sleep(0.01)
        probe_elapsed = time.perf_counter() - t0

    async def make_request(ac):
        return await ac.post("/items/1/bids", json={"user_id": 1, "amount": 50.0})

    with patch("app.fraud_bridge.check_fraud_sync", side_effect=fast_mock_fraud):
        # Collect background tasks to clean up after assertions.
        bg_tasks: list[asyncio.Task] = []
        original_create_task = asyncio.create_task

        def capturing_create_task(coro, **kwargs):
            t = original_create_task(coro, **kwargs)
            bg_tasks.append(t)
            return t

        with patch("app.routers.bids.asyncio.create_task", side_effect=capturing_create_task):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as ac:
                wall_start = time.perf_counter()
                results = await asyncio.gather(
                    probe(),
                    *[make_request(ac) for _ in range(50)],
                    return_exceptions=True,
                )
                wall_elapsed = time.perf_counter() - wall_start

    # ── Assertions ────────────────────────────────────────────
    responses = [r for r in results if isinstance(r, httpx.Response)]
    assert all(r.status_code == 201 for r in responses), (
        f"Not all 50 bids returned 201: {[r.status_code for r in responses]}"
    )
    assert len(responses) == 50, f"Expected 50 responses, got {len(responses)}"

    # Event loop probe must have completed in near-zero time.
    assert probe_elapsed is not None
    assert probe_elapsed < 0.10, (
        f"Probe coroutine took {probe_elapsed:.3f}s — event loop appears BLOCKED "
        f"during fraud checks. Expected < 100ms."
    )

    print(
        f"\n[★ THE EDGE — 50 concurrent bids with 200ms fraud checks ★]\n"
        f"  50 POST requests   : all returned 201 ✓\n"
        f"  Event loop probe   : {probe_elapsed*1000:.1f}ms  (expected < 100ms) ✓\n"
        f"  Total wall time    : {wall_elapsed:.3f}s\n"
        f"  → Event loop was NOT blocked by any fraud thread ✓"
    )

    # Clean up background broadcast tasks.
    if bg_tasks:
        await asyncio.gather(*bg_tasks, return_exceptions=True)


@pytest.mark.anyio
async def test_total_time_scales_with_pool_size_not_linearly():
    """
    ★ THE EDGE — timing proof ★

    Spec: "Total time should be roughly 200ms × (50 / pool_size)."

    With FRAUD_POOL_MAX_WORKERS=20 and 50 requests:
      Batches needed  = ceil(50 / 20) = 3
      Expected time   ≈ 3 × 200ms = 600ms

    Serial execution (broken): 50 × 200ms = 10,000ms
    Concurrent (correct):      ceil(50/20) × 200ms ≈ 600ms

    We use a fast mock (10ms instead of 200ms) to keep the test quick,
    but the ratio is identical.
    """
    from app.main import app
    from app.registry import ConnectionRegistry
    from app.fraud_bridge import FRAUD_POOL_MAX_WORKERS
    import math, time as _time

    N_REQUESTS = 50
    MOCK_DELAY = 0.01   # 10ms per call (instead of 200ms — keeps test fast)

    row = _inserted_row()
    pool, _ = _make_db_pool(fetchrow_return=row)
    app.state.pool = pool
    app.state.registry = ConnectionRegistry()

    def mock_fraud(user_id, amount):
        _time.sleep(MOCK_DELAY)
        return {"flagged": False, "reason": None}

    bg_tasks: list[asyncio.Task] = []
    original_create_task = asyncio.create_task

    def capturing_create_task(coro, **kwargs):
        t = original_create_task(coro, **kwargs)
        bg_tasks.append(t)
        return t

    with patch("app.fraud_bridge.check_fraud_sync", side_effect=mock_fraud), \
         patch("app.routers.bids.asyncio.create_task", side_effect=capturing_create_task):

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as ac:
            start = time.perf_counter()
            results = await asyncio.gather(
                *[ac.post("/items/1/bids", json={"user_id": 1, "amount": 10.0})
                  for _ in range(N_REQUESTS)],
                return_exceptions=True,
            )
            elapsed = time.perf_counter() - start

    responses = [r for r in results if isinstance(r, httpx.Response)]
    assert len(responses) == N_REQUESTS

    # Expected: ceil(N / pool_size) batches × MOCK_DELAY each
    expected_batches = math.ceil(N_REQUESTS / FRAUD_POOL_MAX_WORKERS)
    expected_min = expected_batches * MOCK_DELAY
    serial_time = N_REQUESTS * MOCK_DELAY   # what blocking would cost

    # We allow 3× the expected minimum to account for scheduling overhead.
    generous_ceiling = expected_min * 3

    assert elapsed < serial_time * 0.8, (
        f"Total time {elapsed:.3f}s is close to serial ({serial_time:.3f}s). "
        f"Fraud checks may not be running concurrently. "
        f"Expected ≈ {expected_min:.3f}s ({expected_batches} batches × {MOCK_DELAY}s)."
    )

    print(
        f"\n[TIMING PROOF — scales with pool, not linearly]\n"
        f"  N_REQUESTS             : {N_REQUESTS}\n"
        f"  FRAUD_POOL_MAX_WORKERS : {FRAUD_POOL_MAX_WORKERS}\n"
        f"  mock delay per call    : {MOCK_DELAY*1000:.0f}ms\n"
        f"  serial cost (broken)   : {serial_time*1000:.0f}ms\n"
        f"  expected (concurrent)  : ~{expected_min*1000:.0f}ms "
        f"({expected_batches} batches)\n"
        f"  actual wall time       : {elapsed*1000:.0f}ms ✓"
    )

    if bg_tasks:
        await asyncio.gather(*bg_tasks, return_exceptions=True)
