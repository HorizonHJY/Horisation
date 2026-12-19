"""Minute-interval ripe reminders, with DB sequence claims before delivery.

An owner's batch is claimed in one transaction so competing workers cannot
split the same pending batch into duplicate reminders. Mark-before-send can
lose a reminder on a crash. The daily collapse is process-local: new sequences
may produce another message after restart or on another gunicorn worker (up
to one per process/day). A persistent notify-day can tighten this after MVP.
"""

from collections import defaultdict
import logging

from Backend.Controller import farm_db, online_registry
from Backend.Controller.friends_socket import _schedule_push
from Backend.Controller.socketio_instance import socketio
from Backend.Service.ai.service import today_key

log = logging.getLogger('archbay.farm_worker')
_started = False
_sent_today = {}


def _run_once():
    try:
        now, day = farm_db._utcnow(), today_key()
        for owner, sent_day in list(_sent_today.items()):
            if sent_day != day:
                del _sent_today[owner]
        grouped = defaultdict(list)
        for plot in farm_db.pending_ripe(now):
            grouped[plot['owner']].append(plot)
        for owner, plots in grouped.items():
            slots = farm_db.mark_ripe_notified(owner, plots, now)
            if not slots or _sent_today.get(owner) == day:
                continue
            _sent_today[owner] = day
            try:
                socketio.emit('farm_ripe', {'count': len(slots), 'slots': slots, 'day': day},
                              room=f'user_{owner}')
            except Exception as exc:
                log.warning('farm ripe socket failed for %s: %s', owner, exc)
            try:
                if not online_registry.is_online(owner):
                    _schedule_push(owner, {'title': 'Farm · Arch Bay',
                                   'body': f'{len(slots)} farm plots are ready to harvest.',
                                   'url': '/farm', 'tag': f'farm-ripe-{day}'}, sender=None)
            except Exception as exc:
                log.warning('farm ripe push failed for %s: %s', owner, exc)
    except Exception as exc:
        log.warning('farm_worker error: %s', exc)


def start_farm_worker():
    """Start once per process, after Socket.IO initialization."""
    global _started
    if _started:
        return
    _started = True

    def _loop():
        while True:
            _run_once()
            socketio.sleep(60)

    try:
        socketio.start_background_task(_loop)
        log.info('farm_worker started')
    except Exception as exc:
        _started = False
        log.warning('farm_worker could not start: %s', exc)
