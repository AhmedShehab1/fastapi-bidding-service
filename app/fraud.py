"""
Fraud Detection Module  (black-box synchronous legacy code)
============================================================

This module represents a third-party or legacy synchronous library that the
async bidding pipeline must integrate without modification.  It is treated as
a black box: we cannot make it async, we cannot remove the blocking sleep,
and we cannot change its signature.

Contract
--------
  check_fraud_sync(user_id: int, amount: float) -> dict

  Returns:
    {"flagged": False, "reason": None}        — bid is clean
    {"flagged": True,  "reason": "<reason>"}  — bid is suspicious

  Raises:
    FraudCheckError  — unrecoverable internal error (treat as 503)

Blocking behaviour
------------------
This function calls time.sleep(0.2) — a real synchronous OS sleep.  It
completely blocks the calling OS thread for 200ms.  If called directly on
the Uvicorn event loop thread, every other coroutine (every in-flight HTTP
request, every WebSocket send) is frozen for that 200ms.

With 50 concurrent bids, direct invocation would add:
  50 × 200ms = 10,000ms = 10 seconds of dead loop time.

The async bridge in fraud_bridge.py moves this call onto a thread-pool
worker, returning control to the event loop immediately.
"""

import logging
import time

logger = logging.getLogger(__name__)


class FraudCheckError(Exception):
    """Raised when the fraud-detection system itself fails."""


# Thresholds that trigger a fraud flag — kept simple for the demo.
_SUSPICIOUS_AMOUNT_THRESHOLD = 1_000_000.00  # bids > $1M are flagged
_KNOWN_BAD_USERS = {0, -1}                   # sentinel user IDs for testing


def check_fraud_sync(user_id: int, amount: float) -> dict:
    """
    Synchronous, CPU/IO-bound fraud check.

    Simulates 200ms of blocking work (database lookup, ML model inference,
    third-party API call — all collapsed into time.sleep for the demo).

    DO NOT call this function directly from an async context.
    Use fraud_bridge.check_fraud_async() instead.

    Parameters
    ----------
    user_id : int   — bidder's account ID
    amount  : float — bid amount in USD

    Returns
    -------
    dict with keys:
      flagged : bool   — True if the bid should be rejected
      reason  : str|None — human-readable reason when flagged
    """
    # ── Simulate 200ms of blocking computation ────────────────
    # In production this would be: ML model scoring, rule-engine
    # evaluation, synchronous DB reads against a fraud ledger, etc.
    time.sleep(0.2)

    # ── Business logic ────────────────────────────────────────
    if user_id in _KNOWN_BAD_USERS:
        logger.warning("Fraud: known bad user_id=%d", user_id)
        return {"flagged": True, "reason": f"user {user_id} is blacklisted"}

    if amount > _SUSPICIOUS_AMOUNT_THRESHOLD:
        logger.warning("Fraud: suspicious amount=%.2f for user_id=%d", amount, user_id)
        return {"flagged": True, "reason": f"amount {amount} exceeds threshold"}

    return {"flagged": False, "reason": None}
