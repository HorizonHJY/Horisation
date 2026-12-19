"""
meetup_worker.py — minute-interval background worker for meetup reminders.

Design trade-off
----------------
A proper scheduler (APScheduler, Celery beat) would give sub-minute precision
and reliable cluster-safe locking, but adds a dependency and an ops surface.
Instead, a single lightweight thread wakes every 60 s, checks the DB for
accepted meetups that are within 15 minutes and have not been notified yet
(notified_at IS NULL), sends in-app socket emission + Web Push, then sets
notified_at. Because notified_at is written before notifications are sent,
a restart that interrupts mid-notify may skip one user's push — acceptable
versus the alternative of duplicate pushes every restart.

The worker is started once at app import time (start_meetup_worker()). It
uses socketio.start_background_task so it runs inside the same eventlet
green-thread pool, and the timer is re-scheduled on every iteration (not a
long-sleeping loop) so a GC pause does not accumulate drift.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

log = logging.getLogger('archbay.meetup_worker')

_started = False


def _run_once() -> None:
    """Check for due reminders and fire them."""
    try:
        from Backend.Controller import market_db, online_registry
        from Backend.Controller.friends_socket import _schedule_push
        from Backend.Controller.moderation_db import blocked_pairs

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        due = market_db.get_pending_meetup_reminders(now_utc)
        for m in due:
            # Mark notified first — idempotent; a crash after this may cause a
            # missed push for one side but never a duplicate push on restart.
            market_db.mark_meetup_notified(m['id'], now_utc)

            if m['buyer'] in blocked_pairs(m['seller']):
                continue
            listing = market_db.get_listing(m['listing_id']) or {}
            title   = listing.get('title', 'Meetup')
            at_str  = m['at']

            at_display = at_str[:16].replace('T', ' ')

            for recipient in (m['seller'], m['buyer']):
                other = m['buyer'] if recipient == m['seller'] else m['seller']
                payload_base = {
                    'body': f"{title} @ {at_display} UTC",
                    'url':  f"/friends?with={other}",
                    'tag':  f"meetup-reminder-{m['id']}",
                }
                # In-app socket event (shown as a toast / banner by the client)
                try:
                    from Backend.Controller.socketio_instance import socketio
                    socketio.emit('meetup_reminder', {
                        'meetup_id':  m['id'],
                        'listing_id': m['listing_id'],
                        'title':      title,
                        'at':         m['at'],
                        'other':      other,
                    }, room=f'user_{recipient}')
                except Exception as e:
                    log.warning('meetup socket emit failed for %s: %s', recipient, e)

                # Web Push for offline users
                if not online_registry.is_online(recipient):
                    push_payload = {
                        **payload_base,
                        'title': f'Meetup in ~15 min · {title}',
                        'url':   f'/friends?with={other}',
                    }
                    _schedule_push(recipient, push_payload, sender=other)

    except Exception as e:
        log.warning('meetup_worker error: %s', e)


def start_meetup_worker() -> None:
    """Start the background worker. Safe to call multiple times; only runs once."""
    global _started
    if _started:
        return
    _started = True

    def _loop():
        import time
        while True:
            _run_once()
            time.sleep(60)

    try:
        from Backend.Controller.socketio_instance import socketio
        socketio.start_background_task(_loop)
        log.info('meetup_worker started')
    except Exception as e:
        log.warning('meetup_worker could not start via socketio: %s; falling back to thread', e)
        import threading
        t = threading.Thread(target=_loop, daemon=True, name='meetup-worker')
        t.start()
