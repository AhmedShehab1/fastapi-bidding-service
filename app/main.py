"""
Real-Time E-commerce Inventory Bidding Service
==============================================
- ASGI Lifespan + asyncpg connection pool with retry backoff
- Async REST read path
- WebSocket ConnectionRegistry (in-process fan-out)
- Redis Pub/Sub pool + per-worker listener task added to lifespan

Lifespan startup order
----------------------
1. asyncpg pool          (with exponential-backoff retry)
2. DB schema             (idempotent CREATE TABLE IF NOT EXISTS)
3. ConnectionRegistry    (local WebSocket registry for this worker)
4. Redis pool            (shared publish connection pool)
5. Listener task         (background asyncio Task — subscribes to Redis,
                          fans out incoming events to local WebSocket registry)

Lifespan shutdown order (reverse)
----------------------------------
1. Cancel + await listener task   → triggers CancelledError in redis_listener
                                    → clean UNSUBSCRIBE + connection close
2. Close Redis pool
3. Close asyncpg pool             → pg_stat_activity = 0 for this app
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from app.pubsub import create_redis_pool, redis_listener
from app.registry import ConnectionRegistry
from app.routers import bids
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
DB_DSN = os.getenv("DB_DSN", "postgresql://bidder:bidder@localhost:5433/biddingdb")
POOL_MIN_SIZE = 5
POOL_MAX_SIZE = 20
RETRY_ATTEMPTS = 5
RETRY_BASE_DELAY = 1.0  # seconds; doubles each attempt, capped at 30s


# ─────────────────────────────────────────────────────────────
# Lifespan  (C2: all shared state lives in app.state — no globals)
# ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    ASGI Lifespan context manager.

    Initialises every shared resource in dependency order and tears them
    down cleanly in reverse order.  No resource is ever stored at module
    level — everything flows through app.state so there is a single,
    unambiguous owner.

    The Edge — zombie subscriptions:
    ---------------------------------
    If this worker process dies via SIGKILL / OOM before the teardown code
    below runs, the OS closes all file descriptors instantly.  Redis detects
    the broken TCP connection (via socket keepalive probes, configured at
    30s in create_redis_pool) and automatically removes the subscription.
    No manual cleanup is required for that path — Redis Pub/Sub is
    stateless and self-healing on TCP closure.

    The teardown code below handles the *clean shutdown* path (SIGTERM,
    rolling restart) where we have time to unsubscribe gracefully.
    """
    # ── 1. asyncpg pool ──────────────────────────────────────
    pool = await _connect_with_retry()
    await _ensure_schema(pool)
    app.state.pool = pool
    logger.info("asyncpg pool ready (min=%d, max=%d)", POOL_MIN_SIZE, POOL_MAX_SIZE)

    # ── 2. Local WebSocket registry ──────────────────────────
    # Still used for in-process fan-out (the listener task calls
    # broadcast(registry, event) for sockets on this specific worker).
    registry = ConnectionRegistry()
    app.state.registry = registry
    logger.info("WebSocket registry initialised.")

    # ── 3. Redis pool (for PUBLISH calls from POST handler) ──
    redis = create_redis_pool()
    app.state.redis = redis
    logger.info("Redis pool created.")

    # ── 4. Background listener task ──────────────────────────
    # One Task per worker.  Subscribes to "bids:updates" and calls
    # broadcast(registry, event) whenever a message arrives.
    # The Task is cancelled during teardown to trigger a clean UNSUBSCRIBE.
    listener_task = asyncio.create_task(
        redis_listener(registry, redis),
        name="redis-bid-listener",
    )
    app.state.listener_task = listener_task
    logger.info("Redis listener task started.")

    yield  # ← application handles requests here

    # ── Teardown (reverse order) ──────────────────────────────
    logger.info("Shutting down — cancelling Redis listener task...")
    listener_task.cancel()
    try:
        await asyncio.wait_for(listener_task, timeout=5.0)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass  # both are expected on clean shutdown
    logger.info("Redis listener stopped.")

    logger.info("Closing Redis pool...")
    await redis.aclose()
    logger.info("Redis pool closed.")

    logger.info("Closing asyncpg pool...")
    await pool.close()
    logger.info("asyncpg pool closed — zero orphaned connections.")


# ─────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────
async def _connect_with_retry() -> asyncpg.Pool:
    """
    Create the asyncpg connection pool with exponential backoff.

    Without this, a DB that is briefly unreachable at startup causes
    the Uvicorn worker to crash, triggering an infinite Gunicorn
    respawn cycle.
    """
    delay = RETRY_BASE_DELAY
    last_exc: Exception | None = None

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            pool = await asyncpg.create_pool(
                dsn=DB_DSN,
                min_size=POOL_MIN_SIZE,
                max_size=POOL_MAX_SIZE,
                command_timeout=30,
            )
            logger.info("DB pool created on attempt %d.", attempt)
            return pool
        except (OSError, asyncpg.PostgresConnectionError) as exc:
            last_exc = exc
            if attempt < RETRY_ATTEMPTS:
                logger.warning(
                    "DB unreachable (attempt %d/%d): %s — retrying in %.1fs",
                    attempt, RETRY_ATTEMPTS, exc, delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)
            else:
                logger.error("DB still unreachable after %d attempts.", RETRY_ATTEMPTS)

    raise RuntimeError(
        f"Could not connect to database after {RETRY_ATTEMPTS} attempts"
    ) from last_exc


async def _ensure_schema(pool: asyncpg.Pool) -> None:
    """Idempotently create the bids table and index."""
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS bids (
                id          BIGSERIAL PRIMARY KEY,
                item_id     BIGINT         NOT NULL,
                user_id     BIGINT         NOT NULL,
                amount      NUMERIC(14, 2) NOT NULL,
                created_at  TIMESTAMPTZ    DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_bids_item_id ON bids (item_id);
        """)
    logger.info("Schema verified.")


# ─────────────────────────────────────────────────────────────
# Application factory
# ─────────────────────────────────────────────────────────────
def create_app() -> FastAPI:
    app = FastAPI(
        title="Real-Time Inventory Bidding Service",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(bids.router)
    return app


app = create_app()
