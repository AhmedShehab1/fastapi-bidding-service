"""
Bids router

- GET  /items/{item_id}/bids/highest
- POST /items/{item_id}/bids  (validation → fraud → INSERT → publish)
- WS   /ws/bids  (accept → register → recv-loop → deregister)
- Fraud check bridge (sync → thread pool, backpressure via Semaphore)
- POST now publishes to Redis instead of broadcasting locally.
            The per-worker background listener (started in lifespan) receives
            the Redis message and fans it out to that worker's local registry.

All shared state (pool, registry, redis) lives in app.state  (C2 — no globals).
"""

import asyncio
import json
import logging

import asyncpg
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from app.fraud_bridge import (
    check_fraud_async,
    FraudCheckError,
    FraudPoolExhaustedError,
)
from app.pubsub import redis_publish
from app.registry import ConnectionRegistry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["bids"])


# ─────────────────────────────────────────────────────────────
# Async READ path
# ─────────────────────────────────────────────────────────────
@router.get("/items/{item_id}/bids/highest")
async def get_highest_bid(item_id: int, request: Request) -> JSONResponse:
    """
    Return the current highest bid for a given item.

    Pool sourced from app.state (C2). All I/O non-blocking (C3).
    """
    pool: asyncpg.Pool = request.app.state.pool

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT item_id, user_id, amount::float AS amount, created_at
            FROM   bids
            WHERE  item_id = $1
            ORDER  BY amount DESC
            LIMIT  1
            """,
            item_id,
        )

    if row is None:
        raise HTTPException(status_code=404, detail=f"No bids found for item {item_id}")

    return JSONResponse(status_code=200, content={
        "item_id":    row["item_id"],
        "user_id":    row["user_id"],
        "amount":     row["amount"],
        "created_at": row["created_at"].isoformat(),
    })


# Slow-query variant used only by concurrency tests.
@router.get("/items/{item_id}/bids/highest/slow")
async def get_highest_bid_slow(item_id: int, request: Request) -> JSONResponse:
    pool: asyncpg.Pool = request.app.state.pool
    async with pool.acquire() as conn:
        await conn.execute("SELECT pg_sleep(2)")
        row = await conn.fetchrow(
            "SELECT item_id, user_id, amount::float AS amount, created_at "
            "FROM bids WHERE item_id = $1 ORDER BY amount DESC LIMIT 1",
            item_id,
        )
    if row is None:
        raise HTTPException(status_code=404, detail=f"No bids found for item {item_id}")
    return JSONResponse(status_code=200, content={
        "item_id":    row["item_id"],
        "user_id":    row["user_id"],
        "amount":     row["amount"],
        "created_at": row["created_at"].isoformat(),
    })


# ─────────────────────────────────────────────────────────────
# Async WRITE path
# ─────────────────────────────────────────────────────────────
MAX_BODY_BYTES = 64 * 1024  # 64 KB


@router.post("/items/{item_id}/bids", status_code=201)
async def create_bid(item_id: int, request: Request) -> JSONResponse:
    """
    Ingest a new bid, run fraud detection, persist, and publish to Redis.

    Full pipeline:
      1. Content-Length guard       — reject oversized payloads
      2. Async body read            — catches ClientDisconnect without crashing
      3. JSON parse                 — 400 on malformed input
      4. Field validation           — 422 on missing/invalid fields
      5. Fraud check                — asyncio.run_in_executor → thread pool
      6. Non-blocking INSERT        — asyncpg via pool.acquire()
      7. Redis PUBLISH              — publishes to "bids:updates" channel
                                      All workers' listener tasks receive it
                                      and fan out to their local WS registries.
      8. Return 201

    Distribution change:
    --------------------------
    Old behavior:  asyncio.create_task(broadcast(local_registry, event))
             → only reaches sockets on THIS worker.

    New behavior: await redis_publish(redis, event)
              → reaches every worker's listener → every connected client,
              regardless of which worker they connected to.

    redis_publish is fire-and-resilient: a Redis failure is logged but
    does NOT prevent the 201 response — the bid is already persisted.
    """
    # ── 1. Content-Length guard ──────────────────────────────────────
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail=f"Payload too large (max {MAX_BODY_BYTES} bytes)")

    # ── 2. Async body read ───────────────────────────────────────────
    try:
        raw = await request.body()
    except Exception as exc:
        logger.warning("Client disconnected mid-body on item %d: %s", item_id, exc)
        raise HTTPException(status_code=400, detail="Client disconnected during upload")

    if len(raw) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail=f"Payload too large (max {MAX_BODY_BYTES} bytes)")

    # ── 3. JSON parse ─────────────────────────────────────────────────
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Malformed JSON on item %d: %s", item_id, exc)
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}")

    # ── 4. Field validation ───────────────────────────────────────────
    missing = [f for f in ("amount", "user_id") if f not in payload]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required fields: {missing}")

    try:
        amount  = float(payload["amount"])
        user_id = int(payload["user_id"])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid field types: {exc}")

    if amount <= 0:
        raise HTTPException(status_code=422, detail="amount must be positive")

    # ── 5. Fraud check ────────────────────────────────────────────────
    try:
        fraud_result = await check_fraud_async(user_id, amount)
    except FraudPoolExhaustedError as exc:
        logger.warning("Fraud pool exhausted for item %d: %s", item_id, exc)
        raise HTTPException(status_code=503, detail="Fraud check service temporarily unavailable — try again shortly")
    except FraudCheckError as exc:
        logger.error("Fraud check module error for item %d: %s", item_id, exc)
        raise HTTPException(status_code=503, detail="Fraud detection service error")

    if fraud_result["flagged"]:
        logger.warning(
            "Bid REJECTED — fraud: user=%d item=%d amount=%.2f reason=%s",
            user_id, item_id, amount, fraud_result["reason"],
        )
        raise HTTPException(status_code=403, detail=f"Bid rejected: {fraud_result['reason']}")

    # ── 6. Non-blocking INSERT ────────────────────────────────────────
    pool: asyncpg.Pool = request.app.state.pool
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO bids (item_id, user_id, amount)
                VALUES ($1, $2, $3)
                RETURNING id, item_id, user_id, amount::float, created_at
                """,
                item_id, user_id, amount,
            )
    except asyncpg.PostgresError as exc:
        logger.error("DB error inserting bid for item %d: %s", item_id, exc)
        raise HTTPException(status_code=500, detail="Database error")

    logger.info(
        "Bid created: item=%d user=%d amount=%.2f id=%d",
        item_id, user_id, amount, row["id"],
    )

    # ── 7. Redis PUBLISH ───────────────────────────────────
    # All workers' listener tasks will receive this message and call
    # broadcast(local_registry, event) — reaching every connected client
    # across the entire Gunicorn worker pool.
    bid_event = {
        "event":      "new_bid",
        "id":         row["id"],
        "item_id":    row["item_id"],
        "user_id":    row["user_id"],
        "amount":     row["amount"],
        "created_at": row["created_at"].isoformat(),
    }
    redis = request.app.state.redis
    asyncio.create_task(redis_publish(redis, bid_event))

    # ── 8. Return 201 ─────────────────────────────────────────────────
    return JSONResponse(status_code=201, content={
        "id":         row["id"],
        "item_id":    row["item_id"],
        "user_id":    row["user_id"],
        "amount":     row["amount"],
        "created_at": row["created_at"].isoformat(),
    })


# ─────────────────────────────────────────────────────────────
# WebSocket endpoint (unchanged: local registry still
# needed for within-worker fan-out driven by the listener task)
# ─────────────────────────────────────────────────────────────
@router.websocket("/ws/bids")
async def websocket_bids(websocket: WebSocket):
    """
    Accept a WebSocket connection and register it in this worker's registry.

    The Redis Pub/Sub integration does NOT change this endpoint.  The registry is still
    needed — the background listener task calls broadcast(registry, event)
    to push messages to all sockets registered on THIS worker.

    Lifecycle: accept → register → recv-loop → remove (finally).
    """
    registry: ConnectionRegistry = websocket.app.state.registry

    await websocket.accept()
    await registry.add(websocket)
    logger.info("WebSocket accepted and registered.")

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected cleanly.")
    except Exception as exc:
        logger.warning("WebSocket error: %s", exc)
    finally:
        await registry.remove(websocket)
