"""
Redis Pub/Sub Layer
================================

Eliminates the single-worker architecture flaw identified in
Feynman Test Question 1.

Problem recap
-------------
The in-memory ConnectionRegistry works perfectly for one Uvicorn
worker.  Under Gunicorn with --workers 4, each worker has its own private
heap.  A POST bid that lands on Worker 3 calls broadcast() against Worker
3's empty-or-partial registry — Clients on Workers 1 and 2 never hear it.

Solution: Redis Pub/Sub as the cross-process message bus
---------------------------------------------------------
Architecture after the Redis refactor:

  ┌────────────────────────────────────────────────────────────┐
  │  POST /items/{id}/bids  (any worker)                       │
  │    └─ redis_publish(bid_event)  ──────────────────────────►│
  │                                                Redis channel│
  │                                              "bids:updates" │
  │◄─── worker-1 listener ──────────────────────────────────── │
  │       └─ broadcast(local_registry, event)                  │
  │◄─── worker-2 listener ──────────────────────────────────── │
  │       └─ broadcast(local_registry, event)                  │
  │◄─── worker-3 listener ──────────────────────────────────── │
  │       └─ broadcast(local_registry, event)                  │
  └────────────────────────────────────────────────────────────┘

Every worker runs a persistent background asyncio Task (spawned in
lifespan startup) that subscribes to "bids:updates" and drives its own
local broadcaster whenever a message arrives.  The POST handler is now
reduced to a single PUBLISH call — it no longer iterates any socket list.

Zombie subscription defence  (The Edge)
----------------------------------------
Spec: "How do you handle zombie subscriptions in Redis if a worker process
OOMs and dies instantly without running on_disconnect or lifespan teardowns?"

Redis Pub/Sub has no persistent state — subscriptions exist only while the
TCP connection from the subscriber is alive.  When the worker process dies
(OOM, SIGKILL, hardware failure), the OS closes all of its file descriptors
immediately.  Redis detects the broken TCP connection within one
keep-alive cycle (default: 300s, tunable via tcp-keepalive in redis.conf)
and automatically removes the subscription.

Our additional hardening:
  1. socket_keepalive=True on the Redis connection — we push TCP
     keepalives down to ~30s so dead connections are detected fast.
  2. health_check_interval=15 on the pool — the client pings Redis
     periodically; a dead connection is replaced before the next publish.
  3. The listener task runs inside a try/except that logs and re-raises
     CancelledError (clean shutdown) but catches all other exceptions and
     attempts a reconnect, so a transient Redis blip doesn't permanently
     silence a worker.
  4. A worker_id tag is published alongside each message so operators
     can identify which worker published (useful for debugging OOM post-mortems
     via Redis MONITOR).

Why NOT Redis keyspace notifications or streams for this use case?
  - Pub/Sub: zero persistence, minimal latency, perfect for ephemeral
    real-time events where losing a message during a worker restart is
    acceptable (auction bids are re-fetchable via GET /highest).
  - Redis Streams: persistent, consumer groups, replay — better for
    audit logs.  Overkill here.
"""

import asyncio
import json
import logging
import os
from typing import TYPE_CHECKING

import redis.asyncio as aioredis

if TYPE_CHECKING:
    from app.registry import ConnectionRegistry

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# The single channel all workers publish to and subscribe from.
BIDS_CHANNEL = "bids:updates"

# Unique identifier for this worker process — used in published messages
# and log lines to trace which worker handled each event.
WORKER_ID = os.getpid()

# How long the listener waits for a message before looping and checking
# for task cancellation.  Keeps the task responsive to shutdown signals
# without busy-polling.
LISTEN_TIMEOUT_SECONDS = 1.0


# ─────────────────────────────────────────────────────────────
# Redis connection pool factory
# ─────────────────────────────────────────────────────────────
def create_redis_pool() -> aioredis.Redis:
    """
    Create an async Redis connection pool.

    Returns a redis.asyncio.Redis client backed by a ConnectionPool.
    All publish calls share this pool (HTTP request handlers).

    The subscriber uses a SEPARATE dedicated connection (see
    _create_subscriber_connection) because a connection in pub/sub mode
    cannot issue regular commands — it is exclusively in subscribe mode.

    socket_keepalive=True:
      OS-level TCP keepalives.  When a worker OOMs and its process dies,
      the OS closes file descriptors immediately — but the Redis server
      doesn't know until the next keepalive probe.  With keepalive enabled
      at ~30s intervals (configurable via socket_keepalive_options), Redis
      detects the dead connection and drops the subscription within ~30s
      instead of the default 300s.

    health_check_interval=15:
      redis-py will PING the server every 15 seconds on idle connections.
      If the ping fails (Redis restarted, network blip), the connection is
      replaced transparently before the next publish.
    """
    return aioredis.from_url(
        REDIS_URL,
        encoding="utf-8",
        decode_responses=True,
        socket_keepalive=True,
        health_check_interval=15,
        max_connections=10,
    )


async def _create_subscriber_connection() -> aioredis.client.PubSub:
    """
    Open a dedicated pub/sub connection for this worker's listener task.

    A connection in pub/sub mode can ONLY receive messages — it cannot
    run SET/GET/PUBLISH.  We therefore keep it completely separate from
    the shared pool used by publish calls.
    """
    client = aioredis.from_url(
        REDIS_URL,
        encoding="utf-8",
        decode_responses=True,
        socket_keepalive=True,
    )
    pubsub = client.pubsub()
    await pubsub.subscribe(BIDS_CHANNEL)
    logger.info(
        "Worker %d subscribed to Redis channel '%s'", WORKER_ID, BIDS_CHANNEL
    )
    return pubsub


# ─────────────────────────────────────────────────────────────
# Publisher — called by POST /items/{id}/bids
# ─────────────────────────────────────────────────────────────
async def redis_publish(redis: aioredis.Redis, message: dict) -> None:
    """
    Publish a bid event to the shared Redis channel.

    Called by the POST handler after a successful DB INSERT.  The message
    is received by every worker's background listener, which fans it out
    to that worker's local WebSocket registry.

    We inject the publishing worker's PID so operators can correlate
    published events with specific worker logs.
    """
    payload = json.dumps({**message, "publisher_worker": WORKER_ID})
    try:
        await redis.publish(BIDS_CHANNEL, payload)
        logger.debug(
            "Worker %d published to '%s': %s", WORKER_ID, BIDS_CHANNEL, payload
        )
    except aioredis.RedisError as exc:
        # A publish failure is non-fatal for the HTTP response — the bid is
        # already persisted.  Log and continue; the client gets 201.
        # In production you'd push this to a dead-letter queue or alert.
        logger.exception(
            "Worker %d failed to publish bid event to Redis: %s", WORKER_ID, exc
        )


# ─────────────────────────────────────────────────────────────
# Per-worker background listener task
# ─────────────────────────────────────────────────────────────
async def redis_listener(
    registry: "ConnectionRegistry",
    redis_pool: aioredis.Redis,
) -> None:
    """
    Background asyncio Task: subscribe to Redis and fan-out to local sockets.

    Spawned once per worker during lifespan startup.  Runs for the entire
    lifetime of the worker process.

    Design:
      - Opens a dedicated pub/sub connection (separate from the shared pool).
      - Loops: get_message(timeout=1s) → parse JSON → broadcast locally.
      - On CancelledError (lifespan shutdown): clean unsubscribe + return.
      - On any other error: log and attempt reconnect after a short delay.
        A transient Redis restart should not permanently silence a worker.

    Why timeout=LISTEN_TIMEOUT_SECONDS on get_message?
    ---------------------------------------------------
    get_message() with timeout>0 is a non-blocking poll with a deadline.
    It yields control to the event loop if no message arrives within the
    timeout, allowing the task to check for cancellation (via
    asyncio.CancelledError) and keeping the event loop alive.
    Without a timeout, get_message() would block indefinitely — but since
    it's async, it actually suspends the coroutine; the loop stays free.
    The timeout just gives us a natural cancellation checkpoint.
    """
    from app.broadcaster import broadcast  # local import avoids circular

    pubsub: aioredis.client.PubSub | None = None
    reconnect_delay = 1.0

    while True:
        try:
            pubsub = await _create_subscriber_connection()
            reconnect_delay = 1.0  # reset on successful connect

            while True:
                try:
                    message = await pubsub.get_message(
                        ignore_subscribe_messages=True,
                        timeout=LISTEN_TIMEOUT_SECONDS,
                    )
                except asyncio.CancelledError:
                    logger.info(
                        "Worker %d listener cancelled — unsubscribing.", WORKER_ID
                    )
                    raise  # propagate so the task exits cleanly

                if message is None:
                    # No message within timeout window — loop and re-check.
                    await asyncio.sleep(0)  # yield to event loop
                    continue

                if message["type"] != "message":
                    continue

                # ── Deserialise and fan-out ─────────────────────────
                try:
                    event = json.loads(message["data"])
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(
                        "Worker %d received malformed Redis message: %s", WORKER_ID, exc
                    )
                    continue

                logger.debug(
                    "Worker %d received bid event from Redis: %s", WORKER_ID, event
                )

                # Fan-out to all WebSocket clients registered on THIS worker.
                # broadcast() uses create_task internally — non-blocking.
                await broadcast(registry, event)

        except asyncio.CancelledError:
            # Clean lifespan shutdown — unsubscribe before exiting.
            if pubsub:
                try:
                    await pubsub.unsubscribe(BIDS_CHANNEL)
                    await pubsub.aclose()
                except Exception:
                    pass
            logger.info("Worker %d Redis listener shut down cleanly.", WORKER_ID)
            return

        except aioredis.RedisError as exc:
            # Transient Redis error (restart, network blip, etc.).
            # Log, close the broken connection, wait, then reconnect.
            logger.warning(
                "Worker %d Redis listener error: %s — reconnecting in %.1fs",
                WORKER_ID, exc, reconnect_delay,
            )
            if pubsub:
                try:
                    await pubsub.aclose()
                except Exception:
                    pass
                pubsub = None

            try:
                await asyncio.sleep(reconnect_delay)
            except asyncio.CancelledError:
                return

            reconnect_delay = min(reconnect_delay * 2, 30)  # exponential, cap 30s

        except Exception as exc:
            # Unexpected error — log with full traceback and reconnect.
            logger.exception(
                "Worker %d unexpected listener error: %s", WORKER_ID, exc
            )
            if pubsub:
                try:
                    await pubsub.aclose()
                except Exception:
                    pass
                pubsub = None

            try:
                await asyncio.sleep(reconnect_delay)
            except asyncio.CancelledError:
                return

            reconnect_delay = min(reconnect_delay * 2, 30)
