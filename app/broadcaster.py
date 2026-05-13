"""
WebSocket Broadcaster
======================

Implements the non-blocking fan-out pattern required by "The Edge" case:

    "One of the connected clients is on a terrible 3G network and isn't
     reading from their TCP buffer. If you `await websocket.send_json()` to
     them, your broadcast loop will hang, starving other connected clients."

Solution: asyncio.create_task  + asyncio.wait_for timeout
----------------------------------------------------------

Instead of awaiting each send sequentially:

    BAD  ──  for ws in sockets:
                 await ws.send_json(msg)   # hangs on slow client!

We fire every send as an independent Task, then gather them all with a
per-task timeout.  A slow or dead socket's task either times out or raises
a connection error — its exception is caught inside the task and the socket
is evicted from the registry.  Every other client's task runs independently;
none of them wait for the problematic client.

Timeline (correct implementation):
  t=0ms   broadcast() called, N tasks spawned
  t=1ms   fast clients receive the message
  t=2001ms slow-client task times out → socket evicted
  t=2001ms broadcast() returns (after asyncio.gather on all tasks)

Timeline (naive sequential await — what we avoid):
  t=0ms   broadcast() called
  t=2000ms slow client send finally completes (or times out blocking the loop)
  t=2001ms fast clients finally get the message (2 seconds late!)

SEND_TIMEOUT_SECONDS
--------------------
How long to wait for a single client's TCP buffer to drain before
declaring it "too slow" and dropping the connection.  2 seconds is generous
for a real-time auction; tighten to 0.5s in production if you care about
strict ordering guarantees.
"""

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.registry import ConnectionRegistry

logger = logging.getLogger(__name__)

# How long to wait for any single client's send to complete.
# A client whose TCP buffer is full for longer than this is evicted.
SEND_TIMEOUT_SECONDS = 2.0


async def broadcast(registry: "ConnectionRegistry", message: dict[str, Any]) -> None:
    """
    Fan-out `message` as JSON to every socket in the registry.

    Each send runs as an independent asyncio Task so that:
      - No single slow/dead client can block any other client.
      - The broadcast function itself returns as soon as all tasks are
        either done or timed out (controlled by asyncio.gather).

    Sockets that raise any error (BrokenPipeError, ConnectionResetError,
    WebSocketDisconnect, asyncio.TimeoutError) are silently evicted from
    the registry.  The POST handler that triggered the broadcast does not
    care about individual send failures — it already returned 201.

    Parameters
    ----------
    registry : ConnectionRegistry
        The live registry held in app.state.registry.
    message : dict
        The JSON-serialisable payload to push to all clients.
    """
    sockets = await registry.snapshot()

    if not sockets:
        return  # fast-path: nobody connected, nothing to do

    # Spawn one task per socket — all run concurrently on the event loop.
    tasks = [
        asyncio.create_task(_send_one(registry, ws, message))
        for ws in sockets
    ]

    # Wait for *all* tasks to finish (or be cancelled).
    # return_exceptions=True means one task's failure doesn't cancel others.
    await asyncio.gather(*tasks, return_exceptions=True)


async def _send_one(
    registry: "ConnectionRegistry",
    ws: Any,
    message: dict[str, Any],
) -> None:
    """
    Send `message` to a single WebSocket with a hard timeout.

    On any failure the socket is removed from the registry and closed.
    This function is always called inside a Task — exceptions are
    swallowed by the gather in broadcast() via return_exceptions=True,
    but we log them here for observability.

    Why asyncio.wait_for?
    ---------------------
    `send_json` internally awaits the underlying transport's write buffer.
    If the client's TCP receive buffer is full (3G network, paused consumer),
    this await never completes.  wait_for wraps it in a coroutine that
    raises TimeoutError after SEND_TIMEOUT_SECONDS, breaking the deadlock.
    """
    try:
        await asyncio.wait_for(ws.send_json(message), timeout=SEND_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        logger.warning("WS send timed out (%.1fs) — evicting slow client", SEND_TIMEOUT_SECONDS)
        await _evict(registry, ws)
    except Exception as exc:
        # Covers: WebSocketDisconnect, ConnectionResetError, BrokenPipeError,
        # RuntimeError("WebSocket is not connected"), and any Starlette variant.
        logger.warning("WS send failed — evicting dead client: %s", exc)
        await _evict(registry, ws)


async def _evict(registry: "ConnectionRegistry", ws: Any) -> None:
    """Remove a socket from the registry and attempt a clean close."""
    await registry.remove(ws)
    try:
        await ws.close()
    except Exception:
        pass  # already closed — nothing to do
