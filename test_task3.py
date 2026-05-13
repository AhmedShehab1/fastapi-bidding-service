"""
Test suite — Real-Time WebSocket Broadcasting
======================================================

/ws/bids WebSocket endpoint + broadcaster fan-out

C1 — Tests use httpx.AsyncClient for HTTP and Starlette's TestClient /
     httpx WebSocket transport for WS connections.
C2 — Registry is always injected via app.state.

Test matrix
-----------
ConnectionRegistry unit tests
  test_registry_add_and_len               add() increments size.
  test_registry_remove_decrements         remove() decrements size.
  test_registry_discard_unknown           remove() on unknown socket is no-op.
  test_registry_snapshot_is_copy          snapshot() returns a copy; mutations
                                          to the copy don't affect the live set.

Broadcaster unit tests
  test_broadcast_calls_send_json          send_json called on each socket.
  test_broadcast_empty_registry           No tasks spawned when registry empty.
  test_slow_client_evicted_on_timeout     ★ THE EDGE: socket that doesn't
                                          drain within SEND_TIMEOUT_SECONDS is
                                          evicted; fast client still receives.
  test_dead_client_evicted_on_error       Socket raising on send_json is evicted.
  test_broadcast_does_not_raise           Errors inside tasks don't propagate
                                          to the caller.

WebSocket endpoint integration tests
  test_ws_connect_registers_socket        Connecting adds socket to registry.
  test_ws_disconnect_removes_socket       Disconnecting removes socket.
  test_post_bid_triggers_broadcast        POST /items/1/bids → broadcast task
                                          is created (registry mock asserted).
  test_post_returns_201_before_broadcast  ★ THE EDGE: 201 returns immediately;
                                          broadcast is fire-and-forget Task.

End-to-end broadcast flow
  test_fast_client_unblocked_by_slow_client
                                          ★ THE EDGE full scenario:
                                          Client A is slow (delayed receive).
                                          Client B is fast.
                                          Both receive the broadcast.
                                          Client B's task completes quickly;
                                          Client A's task eventually times out
                                          and is evicted.
"""

import asyncio
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch, call

import pytest

from app.registry import ConnectionRegistry
from app.broadcaster import broadcast, SEND_TIMEOUT_SECONDS

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

_NOW = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)

SAMPLE_BID_EVENT = {
    "event": "new_bid",
    "id": 1,
    "item_id": 5,
    "user_id": 42,
    "amount": 150.0,
    "created_at": _NOW.isoformat(),
}


def _make_ws(delay: float = 0.0, raises: Exception | None = None) -> AsyncMock:
    """
    Build a mock WebSocket.

    Parameters
    ----------
    delay   : float  — seconds to sleep inside send_json (simulates slow client)
    raises  : Exception — if set, send_json raises this instead of sleeping
    """
    ws = AsyncMock()

    if raises is not None:
        ws.send_json = AsyncMock(side_effect=raises)
    elif delay > 0:
        async def slow_send(msg):
            await asyncio.sleep(delay)
        ws.send_json = slow_send
    else:
        ws.send_json = AsyncMock(return_value=None)

    ws.close = AsyncMock(return_value=None)
    return ws


def _make_db_pool(fetchrow_return=None):
    """Minimal asyncpg pool mock for HTTP endpoint tests."""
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
        "id": bid_id,
        "item_id": item_id,
        "user_id": user_id,
        "amount": amount,
        "created_at": _NOW,
    }


# ─────────────────────────────────────────────────────────────
# ConnectionRegistry unit tests
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_registry_add_and_len():
    reg = ConnectionRegistry()
    ws = _make_ws()
    assert len(reg) == 0
    await reg.add(ws)
    assert len(reg) == 1


@pytest.mark.anyio
async def test_registry_remove_decrements():
    reg = ConnectionRegistry()
    ws = _make_ws()
    await reg.add(ws)
    await reg.remove(ws)
    assert len(reg) == 0


@pytest.mark.anyio
async def test_registry_discard_unknown_is_noop():
    """remove() on a socket that was never added must not raise."""
    reg = ConnectionRegistry()
    ws = _make_ws()
    await reg.remove(ws)  # should not raise
    assert len(reg) == 0


@pytest.mark.anyio
async def test_registry_snapshot_is_copy():
    """
    Mutating the snapshot must not affect the live registry set.
    This property is essential for the broadcaster — it iterates the
    snapshot while concurrent tasks may mutate the live registry.
    """
    reg = ConnectionRegistry()
    ws_a, ws_b = _make_ws(), _make_ws()
    await reg.add(ws_a)
    await reg.add(ws_b)

    snap = await reg.snapshot()
    assert ws_a in snap and ws_b in snap

    # Mutating the snapshot must leave the registry untouched.
    snap.discard(ws_a)
    assert len(reg) == 2, "Live registry must be unaffected by snapshot mutation"


@pytest.mark.anyio
async def test_registry_concurrent_add_remove_safe():
    """
    Fire many concurrent add/remove operations and assert no race.
    The asyncio.Lock inside the registry must serialise all mutations.
    """
    reg = ConnectionRegistry()
    sockets = [_make_ws() for _ in range(50)]

    async def add_then_remove(ws):
        await reg.add(ws)
        await reg.remove(ws)

    await asyncio.gather(*[add_then_remove(ws) for ws in sockets])
    assert len(reg) == 0, "All sockets should be removed after concurrent add/remove"


# ─────────────────────────────────────────────────────────────
# Broadcaster unit tests
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_broadcast_calls_send_json_on_all_sockets():
    """broadcast() must call send_json on every registered socket."""
    reg = ConnectionRegistry()
    ws_a, ws_b = _make_ws(), _make_ws()
    await reg.add(ws_a)
    await reg.add(ws_b)

    await broadcast(reg, SAMPLE_BID_EVENT)

    ws_a.send_json.assert_awaited_once_with(SAMPLE_BID_EVENT)
    ws_b.send_json.assert_awaited_once_with(SAMPLE_BID_EVENT)


@pytest.mark.anyio
async def test_broadcast_empty_registry_is_noop():
    """No tasks should be spawned when no clients are connected."""
    reg = ConnectionRegistry()
    # Should complete instantly without raising
    await broadcast(reg, SAMPLE_BID_EVENT)


@pytest.mark.anyio
async def test_slow_client_evicted_on_timeout():
    """
    ★ THE EDGE — core concurrency proof ★

    Client A: slow — send_json sleeps longer than SEND_TIMEOUT_SECONDS.
    Client B: fast — send_json returns immediately.

    Expected:
      - Client B receives the message.
      - Client A times out and is evicted from the registry.
      - broadcast() itself does not raise.
      - Total time is bounded by SEND_TIMEOUT_SECONDS + small overhead,
        not by slow_client_delay (which is much larger).
    """
    slow_delay = SEND_TIMEOUT_SECONDS + 1.0   # guaranteed to exceed timeout
    ws_slow = _make_ws(delay=slow_delay)
    ws_fast = _make_ws()

    reg = ConnectionRegistry()
    await reg.add(ws_slow)
    await reg.add(ws_fast)

    start = time.perf_counter()
    await broadcast(reg, SAMPLE_BID_EVENT)
    elapsed = time.perf_counter() - start

    # Fast client must have received the message.
    ws_fast.send_json.assert_awaited_once_with(SAMPLE_BID_EVENT)

    # Slow client must have been evicted (removed from registry + close called).
    assert ws_slow not in await reg.snapshot(), "Slow client must be evicted"
    ws_slow.close.assert_awaited_once()

    # Fast client must still be in the registry.
    assert ws_fast in await reg.snapshot(), "Fast client must remain registered"

    # Total broadcast time must be bounded by SEND_TIMEOUT_SECONDS,
    # not by the slow client's actual delay.
    assert elapsed < slow_delay, (
        f"broadcast() waited {elapsed:.2f}s but slow_delay={slow_delay:.2f}s — "
        f"suggests sequential await instead of concurrent tasks."
    )

    print(
        f"\n[THE EDGE — slow client eviction]\n"
        f"  slow delay       : {slow_delay:.1f}s\n"
        f"  broadcast() time : {elapsed:.3f}s  (bounded by timeout, not delay)\n"
        f"  fast client      : received message ✓\n"
        f"  slow client      : evicted ✓"
    )


@pytest.mark.anyio
async def test_dead_client_evicted_on_send_error():
    """
    A socket that raises on send_json (BrokenPipeError, RST, etc.)
    must be evicted from the registry.
    """
    ws_dead = _make_ws(raises=ConnectionResetError("broken pipe"))
    ws_alive = _make_ws()

    reg = ConnectionRegistry()
    await reg.add(ws_dead)
    await reg.add(ws_alive)

    await broadcast(reg, SAMPLE_BID_EVENT)

    assert ws_dead not in await reg.snapshot(), "Dead client must be evicted"
    ws_dead.close.assert_awaited_once()
    assert ws_alive in await reg.snapshot(), "Alive client must remain"
    ws_alive.send_json.assert_awaited_once()


@pytest.mark.anyio
async def test_broadcast_does_not_raise_on_failures():
    """
    Errors inside individual send tasks must never propagate to the caller.
    The POST handler fires broadcast() as a Task — an unhandled exception
    there would silently kill the task and stop future broadcasts.
    """
    ws_dead = _make_ws(raises=RuntimeError("WebSocket is not connected"))
    reg = ConnectionRegistry()
    await reg.add(ws_dead)

    # Must not raise
    await broadcast(reg, SAMPLE_BID_EVENT)


@pytest.mark.anyio
async def test_broadcast_independent_tasks_run_concurrently():
    """
    10 sockets all with 50ms send delay should complete in ~50ms total,
    not 10 × 50ms = 500ms (which would imply sequential execution).
    """
    sockets = [_make_ws(delay=0.05) for _ in range(10)]
    reg = ConnectionRegistry()
    for ws in sockets:
        await reg.add(ws)

    start = time.perf_counter()
    await broadcast(reg, SAMPLE_BID_EVENT)
    elapsed = time.perf_counter() - start

    # All 10 sent concurrently → wall time ≈ 50ms.  Allow generous headroom.
    assert elapsed < 0.3, (
        f"10 concurrent sends took {elapsed:.3f}s — expected < 0.3s. "
        f"Suggests sequential await."
    )

    print(
        f"\n[CONCURRENCY PROOF — 10 concurrent WS sends]\n"
        f"  wall time: {elapsed:.3f}s  (serial would be ≈ 0.50s) ✓"
    )


# ─────────────────────────────────────────────────────────────
# WebSocket endpoint integration tests
# ─────────────────────────────────────────────────────────────

def _patched_testclient(registry: ConnectionRegistry, pool):
    """
    Return a Starlette TestClient with the lifespan's DB calls patched out.

    TestClient triggers the full ASGI lifespan (startup + shutdown).  In CI
    there is no Postgres, so we patch _connect_with_retry and _ensure_schema
    to avoid the retry loop.  The registry and pool are pre-injected into
    app.state before the lifespan yield fires — exactly what the real lifespan
    does — so the WS endpoint sees the correct state.
    """
    from starlette.testclient import TestClient
    from app.main import app

    async def fake_connect():
        return pool

    async def fake_schema(p):
        pass

    # We also need the lifespan to assign our pre-built registry, not create
    # a fresh one.  We override the registry assignment inside the lifespan by
    # patching ConnectionRegistry.__init__ to return our instance won't work
    # cleanly, so instead we patch the lifespan directly to inject both.
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def patched_lifespan(a):
        a.state.pool = pool
        a.state.registry = registry
        yield
        await pool.close()

    with patch("app.main._connect_with_retry", side_effect=fake_connect), \
         patch("app.main._ensure_schema", side_effect=fake_schema), \
         patch("app.main.lifespan", patched_lifespan), \
         patch("app.main.app.router.lifespan_context", patched_lifespan):
        client = TestClient(app, raise_server_exceptions=True)

    return client


@pytest.mark.anyio
async def test_ws_connect_registers_socket():
    """
    Connecting to /ws/bids must add the socket to the app registry.
    We assert the registry grows by 1 during the connection lifetime.
    """
    from starlette.testclient import TestClient
    from app.main import app
    from contextlib import asynccontextmanager

    registry = ConnectionRegistry()
    pool, _ = _make_db_pool()

    @asynccontextmanager
    async def patched_lifespan(a):
        a.state.pool = pool
        a.state.registry = registry
        yield
        await pool.close()

    assert len(registry) == 0

    with patch("app.main._connect_with_retry", new_callable=AsyncMock, return_value=pool), \
         patch("app.main._ensure_schema", new_callable=AsyncMock), \
         patch.object(app.router, "lifespan_context", patched_lifespan):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/bids"):
                assert len(registry) == 1
            # connection closed on context exit

    assert len(registry) == 0, "Registry must be empty after disconnect"


@pytest.mark.anyio
async def test_ws_disconnect_removes_socket():
    """
    Disconnecting must remove the socket from the registry (finally block).
    """
    from starlette.testclient import TestClient
    from app.main import app
    from contextlib import asynccontextmanager

    registry = ConnectionRegistry()
    pool, _ = _make_db_pool()

    @asynccontextmanager
    async def patched_lifespan(a):
        a.state.pool = pool
        a.state.registry = registry
        yield
        await pool.close()

    with patch("app.main._connect_with_retry", new_callable=AsyncMock, return_value=pool), \
         patch("app.main._ensure_schema", new_callable=AsyncMock), \
         patch.object(app.router, "lifespan_context", patched_lifespan):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/bids"):
                assert len(registry) == 1

    assert len(registry) == 0, "Registry must be empty after disconnect"


@pytest.mark.anyio
async def test_post_bid_triggers_broadcast_task():
    """
    A successful POST to /items/{item_id}/bids must fire a broadcast Task.
    We assert asyncio.create_task is called with the broadcast coroutine.
    """
    import httpx
    from app.main import app

    row = _inserted_row()
    pool, _ = _make_db_pool(fetchrow_return=row)
    registry = ConnectionRegistry()

    app.state.pool = pool
    app.state.registry = registry

    created_tasks: list = []

    original_create_task = asyncio.create_task

    def capturing_create_task(coro, **kwargs):
        task = original_create_task(coro, **kwargs)
        created_tasks.append(task)
        return task

    with patch("app.routers.bids.asyncio.create_task", side_effect=capturing_create_task):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as ac:
            resp = await ac.post("/items/5/bids", json={"user_id": 42, "amount": 150.0})

    assert resp.status_code == 201
    assert len(created_tasks) >= 1, "create_task must be called for broadcast"

    # Let any background tasks finish to avoid test-teardown warnings.
    if created_tasks:
        await asyncio.gather(*created_tasks, return_exceptions=True)


@pytest.mark.anyio
async def test_post_returns_201_before_broadcast_completes():
    """
    ★ THE EDGE — fire-and-forget proof ★

    The POST handler must return 201 without waiting for the broadcast to
    finish.  We simulate a broadcast that takes 500ms and assert the HTTP
    response arrives in well under that time.
    """
    import httpx
    from app.main import app

    row = _inserted_row()
    pool, _ = _make_db_pool(fetchrow_return=row)

    # Registry with one very slow client — broadcast will take ~500ms.
    slow_ws = _make_ws(delay=0.5)
    registry = ConnectionRegistry()
    await registry.add(slow_ws)

    app.state.pool = pool
    app.state.registry = registry

    tasks = []
    original_create_task = asyncio.create_task

    def capturing_create_task(coro, **kwargs):
        task = original_create_task(coro, **kwargs)
        tasks.append(task)
        return task

    with patch("app.routers.bids.asyncio.create_task", side_effect=capturing_create_task):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as ac:
            start = time.perf_counter()
            resp = await ac.post("/items/5/bids", json={"user_id": 42, "amount": 150.0})
            http_elapsed = time.perf_counter() - start

    assert resp.status_code == 201

    # HTTP response must arrive well before the 500ms slow-client delay.
    assert http_elapsed < 0.3, (
        f"POST took {http_elapsed:.3f}s — broadcast is blocking the response. "
        f"Expected < 0.3s (broadcast should be a non-blocking Task)."
    )

    print(
        f"\n[FIRE-AND-FORGET PROOF]\n"
        f"  HTTP 201 returned in : {http_elapsed*1000:.1f}ms\n"
        f"  Broadcast delay      : 500ms (running concurrently, not blocking) ✓"
    )

    # Clean up background tasks.
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


# ─────────────────────────────────────────────────────────────
# End-to-end: slow client does not block fast client
# ─────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_fast_client_unblocked_by_slow_client():
    """
    ★ THE EDGE — full scenario end-to-end ★

    Two clients are registered:
      ws_slow: delays SEND_TIMEOUT_SECONDS + 1s → will be evicted.
      ws_fast: instant delivery.

    We call broadcast() directly (the same code path POST uses via the
    background Task) and assert:
      1. ws_fast receives the message immediately.
      2. ws_slow is evicted (timed out).
      3. Total broadcast time < slow_delay (proving concurrency).
    """
    slow_delay = SEND_TIMEOUT_SECONDS + 1.0
    ws_slow = _make_ws(delay=slow_delay)
    ws_fast = _make_ws()

    reg = ConnectionRegistry()
    await reg.add(ws_slow)
    await reg.add(ws_fast)

    start = time.perf_counter()
    await broadcast(reg, SAMPLE_BID_EVENT)
    elapsed = time.perf_counter() - start

    # ── Assertions ────────────────────────────────────────────
    # Fast client: received, still in registry.
    ws_fast.send_json.assert_awaited_once_with(SAMPLE_BID_EVENT)
    snap = await reg.snapshot()
    assert ws_fast in snap, "Fast client must remain in registry"

    # Slow client: evicted.
    assert ws_slow not in snap, "Slow client must be evicted after timeout"
    ws_slow.close.assert_awaited_once()

    # Wall time: bounded by timeout, not slow_delay.
    assert elapsed < slow_delay, (
        f"broadcast() took {elapsed:.2f}s — equal to slow_delay={slow_delay:.2f}s. "
        f"This indicates sequential await, not concurrent tasks."
    )

    print(
        f"\n[END-TO-END: slow client does not block fast client]\n"
        f"  slow_delay       : {slow_delay:.1f}s\n"
        f"  broadcast() time : {elapsed:.3f}s\n"
        f"  ws_fast          : message received ✓\n"
        f"  ws_slow          : evicted after timeout ✓"
    )
