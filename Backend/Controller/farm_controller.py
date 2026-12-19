"""Authenticated /api/farm economy routes; no growth routes or worker yet.

The sliding-window limiter is per-process (up to 4x with four gunicorn workers).
It is anti-spam only: transactions, not the limiter, prevent double spending.
"""

from collections import deque
from threading import Lock
from time import monotonic

from flask import Blueprint, jsonify, request

from Backend.Controller.auth_controller import login_required
from Backend.Controller import farm_config as cfg, farm_db

farm_bp = Blueprint('farm', __name__, url_prefix='/api/farm')
_write_times = {}
_rate_lock = Lock()
_last_prune = 0


def _err(code, message, http_status=400, **params):
    body = {'ok': False, 'code': code, 'error': message}
    if params:
        body['params'] = params
    return jsonify(body), http_status


def _allow_write(owner):
    global _last_prune
    now = monotonic()
    cap, window = cfg.WRITE_RATE
    with _rate_lock:
        if now - _last_prune >= window:
            for user, timestamps in list(_write_times.items()):
                while timestamps and timestamps[0] <= now - window:
                    timestamps.popleft()
                if not timestamps:
                    del _write_times[user]
            _last_prune = now
        timestamps = _write_times.setdefault(owner, deque())
        while timestamps and timestamps[0] <= now - window:
            timestamps.popleft()
        if len(timestamps) >= cap:
            return False
        timestamps.append(now)
        return True


@farm_bp.route('/me', methods=['GET'])
@login_required
def me():
    return jsonify(ok=True, **farm_db.get_me(request.current_user['username']))


@farm_bp.route('/shop', methods=['GET'])
@login_required
def shop():
    return jsonify(ok=True, **farm_db.get_shop(request.current_user['username']))


@farm_bp.route('/warehouse', methods=['GET'])
@login_required
def warehouse():
    return jsonify(ok=True, **farm_db.get_warehouse(request.current_user['username']))


@farm_bp.route('/buy', methods=['POST'])
@login_required
def buy():
    owner = request.current_user['username']
    if not _allow_write(owner):
        return _err('RATE_LIMITED', 'Too many farm writes. Try again shortly.', 429)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _err('BAD_ITEM', 'Expected an item object.')
    try:
        item_type = data.get('item_type')
        if item_type == 'plot':
            result = farm_db.buy_plot(owner)
        elif item_type == 'unlock':
            result = farm_db.unlock_crop(owner, data.get('crop'))
        elif item_type == 'fertilizer':
            result = farm_db.buy_fertilizer(owner, data.get('quantity', 1))
        else:
            return _err('BAD_ITEM', 'Unknown item type.')
    except farm_db.FarmError as exc:
        return _err(exc.code, str(exc), exc.status, **exc.params)
    return jsonify(ok=True, **result)
