"""
activity.py — "when was this person last here?", written cheaply.

Every authenticated request passes through touch_last_seen(). Two gates keep
it from becoming a write per request:

  1. An in-process {username: epoch} map: this worker writes for a given
     person at most once every THROTTLE_SECONDS.
  2. The UPDATE itself is conditional (last_seen_at IS NULL OR older than the
     cutoff), so a second worker that also thinks it is "due" still loses
     the race and writes nothing. market_db.db_touch_last_seen holds the SQL.

Failures never reach the request: a broken write is logged and the request
goes on. No Flask here, so the auth decorators can import it without a cycle.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from Backend.Controller import market_db

log = logging.getLogger('archbay.activity')

THROTTLE_SECONDS = 60

_last_write: dict[str, float] = {}
_lock = threading.Lock()
_suppressed_logged = False


def _due(username: str, now_ts: float) -> bool:
    """Claim this minute for `username` in this process. True = go write."""
    with _lock:
        prev = _last_write.get(username)
        if prev is not None and now_ts - prev < THROTTLE_SECONDS:
            return False
        _last_write[username] = now_ts
        return True


def touch_last_seen(username: str, *, now_ts: float | None = None) -> bool:
    """Record that `username` was just here. Returns True when a row was
    written, False when either gate held it back (or the write failed)."""
    global _suppressed_logged
    if not username:
        return False
    now_ts = time.time() if now_ts is None else now_ts
    if not _due(username, now_ts):
        return False
    now = datetime.fromtimestamp(now_ts, timezone.utc).replace(tzinfo=None)
    cutoff = now - timedelta(seconds=THROTTLE_SECONDS)
    try:
        n = market_db.db_touch_last_seen(username, now, cutoff)
    except Exception:
        log.exception('last_seen write failed for %s', username)
        return False
    if n == 0 and not _suppressed_logged:
        # This process believed the minute was free but the row disagreed:
        # another worker wrote first (expected under gunicorn) or the user
        # row is gone. Said once per process, so a busy site does not fill
        # the log with the normal multi-worker case.
        _suppressed_logged = True
        log.info('last_seen write for %s suppressed by the row condition', username)
    return n == 1


def reset_for_tests() -> None:
    """Forget the in-process gate. Tests only."""
    global _suppressed_logged
    with _lock:
        _last_write.clear()
    _suppressed_logged = False
