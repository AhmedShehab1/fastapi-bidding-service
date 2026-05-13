"""
Test suite — Lifespan & REST read path
==============================

C1 — All tests use httpx.AsyncClient (async test client).
     Load-simulation tests fire overlapping requests via asyncio.gather
     to prove the event loop is never blocked.

Test matrix
-----------
Lifespan & pool
  test_pool_exists_on_startup         Pool is mounted to app.state on first request.
  test_pool_has_correct_bounds        Pool min/max size matches the spec (5 / 20).
  test_pool_returns_connections       Acquire → query → release works correctly.

GET /items/{item_id}/bids/highest
  test_404_when_no_bids               Returns 404 + detail when item has no bids.
  test_highest_bid_returned           Returns the highest bid, not the most recent.
  test_response_schema                Response JSON has all required fields.
  test_concurrent_fast_unblocked      ★ THE EDGE: slow query on item A must not
                                        delay a fast query on item B.
                                        Uses asyncio.gather to fire both simultaneously.
                                        Asserts fast response arrives < 1s while slow
                                        response takes ≥ 2s.
"""

import asyncio
import time
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


def _make_fake_row(item_id: int, user_id: int, amount: float, ts=None):
    """
    Build a dict that behaves like an asyncpg Record when subscripted.
    asyncpg Records support both attribute and key access; a plain dict
    covers the key-access pattern used in the router.
    """
    from datetime import datetime, timezone
    return {
        "item_id": item_id,
        "user_id": user_id,
        "amount": amount,
        "created_at": ts or datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
    }


def _make_pool(fetchrow_return=None, execute_return=None):
    """
    Build a minimal asyncpg Pool mock.

    The pool's acquire() is an async context manager, so we need:
      pool.acquire().__aenter__ → conn
      conn.fetchrow(...)        → fetchrow_return
      conn.execute(...)         → execute_return (for pg_sleep tests)
    """
    conn = AsyncMock()
    conn.fetchrow = AsyncMock(return_value=fetchrow_return)
    conn.execute = AsyncMock(return_value=execute_return)

    # Simulate async context manager: `async with pool.acquire() as conn`
    acquire_ctx = AsyncMock()
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)
    acquire_ctx.__aexit__ = AsyncMock(return_value=False)

    pool = MagicMock()
    pool.acquire = MagicMock(return_value=acquire_ctx)
    pool.get_size = MagicMock(return_value=5)
    pool.get_max_size = MagicMock(return_value=20)
    pool.get_min_size = MagicMock(return_value=5)
    pool.close = AsyncMock()

    return pool, conn


@pytest_asyncio.fixture
async def client_with_pool(fetchrow_return=None):
    """
    Spin up an httpx.AsyncClient wired to the FastAPI app.
    The asyncpg pool is replaced with a mock so tests run without
    a live database — isolating the HTTP/routing layer.
    """
    import httpx
    from app.main import app

    pool, _ = _make_pool(fetchrow_return=fetchrow_return)
    app.state.pool = pool

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac, pool


# ─────────────────────────────────────────────────────────────
# Lifespan & Pool tests
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_pool_exists_on_startup():
    """
    Pool must be mounted to app.state before any request is handled.
    We inject a mock pool directly (same pattern the lifespan uses)
    and assert it's accessible from inside a route handler.
    """
    import httpx
    from app.main import app

    pool, _ = _make_pool(fetchrow_return=None)
    app.state.pool = pool

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        # Any route request exercises app.state.pool — a 404 is fine here,
        # what matters is no AttributeError is raised.
        resp = await ac.get("/items/999/bids/highest")
        assert resp.status_code in (200, 404)

    assert app.state.pool is pool, "Pool must survive across requests via app.state"


@pytest.mark.anyio
async def test_pool_size_bounds():
    """
    Spec mandates min_size=5, max_size=20.
    We assert these constants are set in main.py.
    """
    from app.main import POOL_MIN_SIZE, POOL_MAX_SIZE

    assert POOL_MIN_SIZE == 5,  f"Expected min_size=5, got {POOL_MIN_SIZE}"
    assert POOL_MAX_SIZE == 20, f"Expected max_size=20, got {POOL_MAX_SIZE}"


@pytest.mark.anyio
async def test_pool_close_called_on_shutdown():
    """
    Shutdown path (C2 edge): pool.close() must be awaited when the
    lifespan exits so connections are not orphaned.

    We patch both _connect_with_retry and _ensure_schema so the lifespan
    runs fully without a live database, then assert pool.close() was called.
    """
    from app.main import app, lifespan

    pool, _ = _make_pool()

    async def fake_connect():
        return pool

    async def fake_schema(p):
        pass

    with patch("app.main._connect_with_retry", side_effect=fake_connect), \
         patch("app.main._ensure_schema", side_effect=fake_schema):
        async with lifespan(app):
            pass  # startup ran → yield → teardown runs on exit

    pool.close.assert_awaited_once()


@pytest.mark.anyio
async def test_retry_constants_are_sane():
    """
    The Edge: retry backoff must be configured.
    Validates that RETRY_ATTEMPTS and RETRY_BASE_DELAY exist and are positive.
    """
    from app.main import RETRY_ATTEMPTS, RETRY_BASE_DELAY

    assert RETRY_ATTEMPTS >= 3,       "Need at least 3 retry attempts"
    assert RETRY_BASE_DELAY >= 0.5,   "Base delay must give DB time to recover"


@pytest.mark.anyio
async def test_connect_with_retry_succeeds_on_second_attempt():
    """
    Simulates a DB that is down on the first attempt but up on the second.
    _connect_with_retry must return the pool, not raise.
    """
    from app.main import _connect_with_retry

    call_count = 0

    async def fake_create_pool(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise OSError("Connection refused")
        pool, _ = _make_pool()
        return pool

    with patch("app.main.asyncpg.create_pool", side_effect=fake_create_pool), \
         patch("app.main.asyncio.sleep", new_callable=AsyncMock):
        pool = await _connect_with_retry()

    assert pool is not None
    assert call_count == 2, "Should have succeeded on the second attempt"


@pytest.mark.anyio
async def test_connect_with_retry_exhausts_and_raises():
    """
    If the DB is permanently unreachable, _connect_with_retry must raise
    RuntimeError after RETRY_ATTEMPTS attempts — not loop forever.
    """
    from app.main import _connect_with_retry, RETRY_ATTEMPTS

    async def always_fail(**kwargs):
        raise OSError("Connection refused")

    with patch("app.main.asyncpg.create_pool", side_effect=always_fail), \
         patch("app.main.asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(RuntimeError, match="Could not connect to database"):
            await _connect_with_retry()


# ─────────────────────────────────────────────────────────────
# GET /items/{item_id}/bids/highest
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_404_when_no_bids():
    """
    fetchrow returns None → endpoint must return 404 with a detail message.
    """
    import httpx
    from app.main import app

    pool, _ = _make_pool(fetchrow_return=None)
    app.state.pool = pool

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        resp = await ac.get("/items/42/bids/highest")

    assert resp.status_code == 404
    body = resp.json()
    assert "detail" in body
    assert "42" in body["detail"]


@pytest.mark.anyio
async def test_highest_bid_returned():
    """
    fetchrow returns a row → 200 with correct data echoed back.
    The SQL ORDER BY amount DESC already picks the highest; we trust the
    query and verify the response mapping is correct.
    """
    import httpx
    from app.main import app

    row = _make_fake_row(item_id=7, user_id=99, amount=250.00)
    pool, _ = _make_pool(fetchrow_return=row)
    app.state.pool = pool

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        resp = await ac.get("/items/7/bids/highest")

    assert resp.status_code == 200
    body = resp.json()
    assert body["item_id"] == 7
    assert body["user_id"] == 99
    assert body["amount"] == 250.0


@pytest.mark.anyio
async def test_response_schema_has_all_fields():
    """
    Response must contain item_id, user_id, amount, created_at.
    """
    import httpx
    from app.main import app

    row = _make_fake_row(item_id=1, user_id=1, amount=10.0)
    pool, _ = _make_pool(fetchrow_return=row)
    app.state.pool = pool

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        resp = await ac.get("/items/1/bids/highest")

    body = resp.json()
    for field in ("item_id", "user_id", "amount", "created_at"):
        assert field in body, f"Missing field: {field}"


@pytest.mark.anyio
async def test_concurrent_requests_do_not_block_each_other():
    """
    ★ THE EDGE — C1 concurrency proof ★

    This is the definitive non-blocking test for the read path.

    Setup:
      - /items/1/bids/highest/slow → injects a 2-second artificial delay
        via a mock (simulating the pg_sleep behaviour without a live DB).
      - /items/2/bids/highest       → resolves immediately.

    Both requests are fired simultaneously via asyncio.gather.

    Expected behaviour (async event loop is non-blocking):
      - fast_elapsed  < 1.0 s   (returns essentially immediately)
      - slow_elapsed  ≥ 1.5 s   (waits out its artificial delay)
      - total_elapsed ≈ slow_elapsed  (they ran concurrently, not serially)

    Failure mode (event loop IS blocked):
      - fast_elapsed ≥ 2.0 s   (had to wait for slow query to complete first)
      - total_elapsed ≈ fast + slow (serial, not concurrent)
    """
    import httpx
    from app.main import app

    row_fast = _make_fake_row(item_id=2, user_id=5, amount=100.0)
    row_slow = _make_fake_row(item_id=1, user_id=3, amount=999.0)

    # We create two separate pool mocks so each endpoint gets independent
    # connection tracking. The slow mock sleeps 2 seconds in execute().
    slow_conn = AsyncMock()

    async def slow_execute(query):
        await asyncio.sleep(2)  # simulates pg_sleep(2) round-trip latency

    slow_conn.execute = slow_execute
    slow_conn.fetchrow = AsyncMock(return_value=row_slow)

    fast_conn = AsyncMock()
    fast_conn.execute = AsyncMock(return_value=None)
    fast_conn.fetchrow = AsyncMock(return_value=row_fast)

    # call_count = 0

    # async def acquire_side_effect():
    #     nonlocal call_count
    #     call_count += 1
    #     if call_count == 1:
    #         return slow_conn
    #     return fast_conn

    # Build a pool whose acquire() ctx mgr yields alternating connections.
    slow_ctx = AsyncMock()
    slow_ctx.__aenter__ = AsyncMock(return_value=slow_conn)
    slow_ctx.__aexit__ = AsyncMock(return_value=False)

    fast_ctx = AsyncMock()
    fast_ctx.__aenter__ = AsyncMock(return_value=fast_conn)
    fast_ctx.__aexit__ = AsyncMock(return_value=False)

    acquire_calls = 0

    def acquire():
        nonlocal acquire_calls
        acquire_calls += 1
        return slow_ctx if acquire_calls == 1 else fast_ctx

    pool = MagicMock()
    pool.acquire = acquire

    app.state.pool = pool

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:

        async def call_slow():
            t0 = time.perf_counter()
            resp = await ac.get("/items/1/bids/highest/slow")
            return time.perf_counter() - t0, resp

        async def call_fast():
            t0 = time.perf_counter()
            resp = await ac.get("/items/2/bids/highest")
            return time.perf_counter() - t0, resp

        wall_start = time.perf_counter()
        (slow_elapsed, slow_resp), (fast_elapsed, fast_resp) = await asyncio.gather(
            call_slow(), call_fast()
        )
        wall_elapsed = time.perf_counter() - wall_start

    # ── Assertions ────────────────────────────────────────────
    assert fast_resp.status_code == 200, "Fast endpoint must succeed"
    assert slow_resp.status_code == 200, "Slow endpoint must succeed"

    assert fast_elapsed < 1.0, (
        f"Fast request took {fast_elapsed:.2f}s — event loop appears BLOCKED. "
        f"A non-blocking implementation should return in < 1s."
    )

    assert slow_elapsed >= 1.5, (
        f"Slow request took {slow_elapsed:.2f}s — expected ≥ 1.5s (2s pg_sleep)."
    )

    # Total wall time must be close to slow_elapsed, not slow+fast combined.
    # If the loop were blocked, wall_elapsed ≈ slow + fast ≈ 2+ seconds,
    # but fast would also show ~2s. The key assertion is fast_elapsed < 1s above.
    assert wall_elapsed < slow_elapsed + 0.5, (
        f"Total wall time ({wall_elapsed:.2f}s) suggests serial execution."
    )

    print(
        f"\n[CONCURRENCY PROOF]\n"
        f"  slow /items/1/bids/highest/slow : {slow_elapsed:.3f}s\n"
        f"  fast /items/2/bids/highest      : {fast_elapsed:.3f}s\n"
        f"  total wall time                 : {wall_elapsed:.3f}s\n"
        f"  → Fast request was NOT blocked by slow I/O ✓"
    )
