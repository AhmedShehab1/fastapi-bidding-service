"""
WebSocket Connection Registry
==============================

Owns the set of currently-connected WebSocket objects for this worker
process.  Lives entirely on app.state (C2 — no module-level globals).

Design decisions
----------------
* We use a plain `set` protected by an `asyncio.Lock`.  All mutations
  (add / remove) go through the lock so concurrent connects/disconnects
  during a broadcast never produce a "set changed size during iteration"
  RuntimeError.

* The registry is intentionally process-local.  In a single-Uvicorn-worker
  deployment this is correct.  The Redis Pub/Sub integration replaces this with a
  Redis Pub/Sub channel so broadcasts reach sockets on *every* worker
  process.  This class provides the interface that the broadcaster module
  needs; swapping the backing store only requires changing
  how messages arrive, not the registry's add/remove API.
"""

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.websockets import WebSocket

logger = logging.getLogger(__name__)


class ConnectionRegistry:
    """
    Thread-safe (async-safe) set of live WebSocket connections.

    Usage (inside lifespan):
        registry = ConnectionRegistry()
        app.state.registry = registry

    Usage (inside endpoints):
        registry: ConnectionRegistry = request.app.state.registry
        await registry.add(websocket)
        await registry.remove(websocket)
        async with registry.snapshot() as sockets:
            ...
    """

    def __init__(self) -> None:
        self._connections: set["WebSocket"] = set()
        self._lock = asyncio.Lock()

    async def add(self, ws: "WebSocket") -> None:
        async with self._lock:
            self._connections.add(ws)
        logger.info("WS connected   — registry size: %d", len(self._connections))

    async def remove(self, ws: "WebSocket") -> None:
        async with self._lock:
            self._connections.discard(ws)  # discard: no-op if already gone
        logger.info("WS disconnected — registry size: %d", len(self._connections))

    async def snapshot(self) -> set["WebSocket"]:
        """
        Return a *copy* of the current connection set.

        Why a copy?
        -----------
        The broadcaster iterates this set while individual send-tasks may
        concurrently call registry.remove() on dead sockets.  If we handed
        out the live set, the iteration would race with mutations and raise
        RuntimeError.  A shallow copy is O(n) but n is the number of
        connected clients — acceptable overhead for a broadcast.
        """
        async with self._lock:
            return set(self._connections)

    def __len__(self) -> int:
        return len(self._connections)
