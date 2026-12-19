"""
push_controller.py — Web Push (VAPID) subscriptions + delivery.

Responsibilities
----------------
* Own one table, `web_push_subscription`, mapping a user to the browser
  endpoints the user wants push to land on. One user can have many devices;
  one endpoint belongs to exactly one user.
* Expose a small REST surface the SPA uses to subscribe / unsubscribe and to
  fetch the public VAPID key.
* Offer `notify_push(username, payload)` for other modules to send a push,
  so chat / friend-request / anything-badge code does not need to know
  anything about VAPID.

Keys live in env:
    VAPID_PUBLIC_KEY    (URL-safe base64, raw uncompressed point)
    VAPID_PRIVATE_KEY   (URL-safe base64, 32 bytes)
    VAPID_SUBJECT       ("mailto:you@example.com")
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from flask import Blueprint, jsonify, request, session
from sqlalchemy import Column, DateTime, Integer, String, UniqueConstraint, delete, select

from Backend.Controller.market_db import Base, Session as SessionLocal, engine as _engine
from Backend.Controller.user_manager import user_manager

log = logging.getLogger("archbay.push")

push_bp = Blueprint("push", __name__, url_prefix="/api/push")


# ── Model ─────────────────────────────────────────────────────────────────────
class WebPushSubscription(Base):
    """One browser endpoint we are allowed to push to for one user."""
    __tablename__ = "web_push_subscription"

    id = Column(Integer, primary_key=True)
    username = Column(String(64), nullable=False, index=True)
    endpoint = Column(String(2048), nullable=False)
    p256dh = Column(String(255), nullable=False)
    auth = Column(String(255), nullable=False)
    user_agent = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    last_seen_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        UniqueConstraint("endpoint", name="uq_web_push_endpoint"),
    )


def init_push_db() -> None:
    """Create the subscriptions table if it does not exist."""
    Base.metadata.create_all(bind=_engine, tables=[WebPushSubscription.__table__])


# ── Auth helper ───────────────────────────────────────────────────────────────
def _current_username() -> str | None:
    token = session.get("session_token")
    if not token:
        return None
    user = user_manager.validate_session(token)
    return (user or {}).get("username")


# ── Routes ────────────────────────────────────────────────────────────────────
@push_bp.get("/public-key")
def public_key():
    """Give the SPA the VAPID public key it needs for pushManager.subscribe."""
    key = os.environ.get("VAPID_PUBLIC_KEY", "")
    if not key:
        return jsonify({"error": "push_not_configured"}), 503
    return jsonify({"public_key": key})


@push_bp.post("/subscribe")
def subscribe():
    """Store a PushSubscription for the signed-in user.

    Browser gives us an endpoint + two base64 keys (p256dh, auth). We key on
    endpoint because the browser reuses the same endpoint for the same device
    and overwriting is the right behavior.
    """
    username = _current_username()
    if not username:
        return jsonify({"error": "auth_required"}), 401

    sub = request.get_json(silent=True) or {}
    endpoint = sub.get("endpoint") or ""
    keys = sub.get("keys") or {}
    p256dh = keys.get("p256dh") or ""
    auth = keys.get("auth") or ""
    if not (endpoint and p256dh and auth):
        return jsonify({"error": "invalid_subscription"}), 400

    ua = (request.headers.get("User-Agent") or "")[:255]

    db = SessionLocal()
    try:
        row = db.execute(
            select(WebPushSubscription).where(WebPushSubscription.endpoint == endpoint)
        ).scalar_one_or_none()
        now = datetime.now(timezone.utc)
        if row is None:
            row = WebPushSubscription(
                username=username, endpoint=endpoint,
                p256dh=p256dh, auth=auth, user_agent=ua,
                created_at=now, last_seen_at=now,
            )
            db.add(row)
        else:
            row.username = username
            row.p256dh = p256dh
            row.auth = auth
            row.user_agent = ua
            row.last_seen_at = now
        db.commit()
    finally:
        db.close()

    return jsonify({"ok": True})


@push_bp.post("/unsubscribe")
def unsubscribe():
    sub = request.get_json(silent=True) or {}
    endpoint = sub.get("endpoint") or ""
    if not endpoint:
        return jsonify({"error": "invalid_subscription"}), 400
    db = SessionLocal()
    try:
        db.execute(delete(WebPushSubscription).where(WebPushSubscription.endpoint == endpoint))
        db.commit()
    finally:
        db.close()
    return jsonify({"ok": True})


# ── Delivery ──────────────────────────────────────────────────────────────────
def _vapid_claims() -> dict[str, str]:
    return {"sub": os.environ.get("VAPID_SUBJECT", "mailto:admin@example.com")}


def _private_key() -> str:
    return os.environ.get("VAPID_PRIVATE_KEY", "")


def notify_push(username: str, payload: dict[str, Any], *, sender: str | None = None) -> int:
    """Send one push payload to every endpoint registered for `username`.

    A supplied sender is checked against bidirectional blocks before delivery.
    Returns the count of endpoints we attempted to deliver to. 404/410
    responses from the push service mean the endpoint has expired and we
    delete those rows so we never try them again.
    """
    if sender:
        from Backend.Controller.moderation_db import blocked_pairs
        if sender in blocked_pairs(username):
            return 0

    priv = _private_key()
    if not priv:
        log.warning("notify_push: VAPID_PRIVATE_KEY not set; skipping")
        return 0

    try:
        from pywebpush import webpush, WebPushException
    except ImportError:
        log.warning("notify_push: pywebpush not installed; skipping")
        return 0

    db = SessionLocal()
    try:
        rows = db.execute(
            select(WebPushSubscription).where(WebPushSubscription.username == username)
        ).scalars().all()
        stale: list[int] = []
        delivered = 0
        claims = _vapid_claims()
        body = json.dumps(payload)
        for row in rows:
            subscription_info = {
                "endpoint": row.endpoint,
                "keys": {"p256dh": row.p256dh, "auth": row.auth},
            }
            try:
                webpush(
                    subscription_info=subscription_info,
                    data=body,
                    vapid_private_key=priv,
                    vapid_claims=dict(claims),
                    ttl=60 * 60 * 24,
                )
                delivered += 1
            except WebPushException as e:
                status = getattr(getattr(e, "response", None), "status_code", 0)
                if status in (404, 410):
                    # Browser dropped this endpoint. Forget it.
                    stale.append(row.id)
                else:
                    log.warning("notify_push failure for %s: %s", username, e)
            except Exception as e:  # pragma: no cover - defensive
                log.warning("notify_push unexpected error for %s: %s", username, e)
        if stale:
            db.execute(delete(WebPushSubscription).where(WebPushSubscription.id.in_(stale)))
            db.commit()
        return delivered
    finally:
        db.close()
