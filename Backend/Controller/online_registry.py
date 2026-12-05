"""
online_registry.py — Where "is this user online right now?" lives.

Why a module: before this, each worker kept its own `_online` dict. Fine
with one worker; immediately wrong the moment we scale out or run alongside
a worker that spawned socket connections from another process. The source
of truth has to live somewhere every worker can see.

Model:
  - Redis set per user, keyed `online_sids:<username>`, storing socket sids.
  - A sid belongs to exactly one username; we also keep a reverse hash
    `online_sid_user` mapping sid -> username for the O(1) disconnect path.
  - Membership check is a single EXISTS + SCARD.

Fallback:
  - If Redis is unreachable (dev without redis or a transient outage), we
    fall back to a process-local dict. Correctness in that mode is limited
    to this worker — the comment in friends_socket called this out before,
    now the fallback is explicit rather than the default.

All functions are safe to call from eventlet greenlets (redis-py uses the
patched socket module).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Iterable

log = logging.getLogger("archbay.online")

# Local fallback state — module-level, protected by a lock so two greenlets
# writing at once don't corrupt it.
_local_sid_to_user: dict[str, str] = {}
_local_user_to_sids: dict[str, set[str]] = {}
_local_lock = threading.Lock()

# Redis client is lazily created; the Flask app wires redis URL via env.
_redis_client = None
_redis_tried = False


def _redis():
    """Return a connected redis client, or None if Redis isn't available."""
    global _redis_client, _redis_tried
    if _redis_client is not None:
        return _redis_client
    if _redis_tried:
        return None
    _redis_tried = True
    url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
    try:
        import redis
        client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=1.5)
        client.ping()
        _redis_client = client
        log.info("online_registry: using Redis at %s", url)
        return _redis_client
    except Exception as e:
        log.warning("online_registry: Redis unavailable (%s); using in-process fallback", e)
        return None


# ── Mutations ─────────────────────────────────────────────────────────────────
def mark_online(sid: str, username: str) -> None:
    r = _redis()
    if r is not None:
        try:
            pipe = r.pipeline()
            pipe.sadd(f"online_sids:{username}", sid)
            pipe.hset("online_sid_user", sid, username)
            pipe.expire(f"online_sids:{username}", 60 * 60 * 6)  # safety TTL
            pipe.execute()
            return
        except Exception as e:
            log.warning("mark_online: redis write failed (%s); using local", e)
    with _local_lock:
        _local_sid_to_user[sid] = username
        _local_user_to_sids.setdefault(username, set()).add(sid)


def mark_offline(sid: str) -> str | None:
    """Remove a sid; return the username it belonged to, or None."""
    r = _redis()
    if r is not None:
        try:
            username = r.hget("online_sid_user", sid)
            if username:
                pipe = r.pipeline()
                pipe.srem(f"online_sids:{username}", sid)
                pipe.hdel("online_sid_user", sid)
                pipe.execute()
            return username
        except Exception as e:
            log.warning("mark_offline: redis read failed (%s); using local", e)
    with _local_lock:
        username = _local_sid_to_user.pop(sid, None)
        if username:
            bucket = _local_user_to_sids.get(username)
            if bucket is not None:
                bucket.discard(sid)
                if not bucket:
                    _local_user_to_sids.pop(username, None)
        return username


# ── Queries ───────────────────────────────────────────────────────────────────
def is_online(username: str) -> bool:
    r = _redis()
    if r is not None:
        try:
            return bool(r.scard(f"online_sids:{username}"))
        except Exception as e:
            log.warning("is_online: redis read failed (%s); using local", e)
    with _local_lock:
        bucket = _local_user_to_sids.get(username)
        return bool(bucket)


def online_users() -> list[str]:
    """List every currently connected username. Snapshot; may be stale."""
    r = _redis()
    if r is not None:
        try:
            # SCAN rather than KEYS because production keyspace is live.
            names: set[str] = set()
            for key in r.scan_iter(match="online_sids:*", count=200):
                if r.scard(key):
                    names.add(key.split(":", 1)[1])
            return sorted(names)
        except Exception as e:
            log.warning("online_users: redis scan failed (%s); using local", e)
    with _local_lock:
        return sorted(_local_user_to_sids.keys())


def username_for_sid(sid: str) -> str | None:
    r = _redis()
    if r is not None:
        try:
            return r.hget("online_sid_user", sid)
        except Exception as e:
            log.warning("username_for_sid: redis read failed (%s); using local", e)
    with _local_lock:
        return _local_sid_to_user.get(sid)
