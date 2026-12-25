"""Authenticated farm economy, growth and friend routes.

The sliding-window limiter is per-process (up to 4x with four gunicorn workers).
It is anti-spam only: transactions, not the limiter, prevent double spending.
"""

from collections import deque
from functools import wraps
import re
from threading import Lock
from time import monotonic

from flask import Blueprint, current_app, jsonify, request

from Backend.Controller.auth_controller import login_required
from Backend.Controller import farm_config as cfg, farm_db, pet_controller, xp_db
from Backend.Controller.friends_socket import _push_if_offline
from Backend.Controller.socketio_instance import socketio

farm_bp = Blueprint('farm', __name__, url_prefix='/api/farm')
# Open to every signed-in member since 2026-12-25. True closes the API again
# to everyone but horizon (the page and menu gates would have to follow).
FARM_CLOSED_BETA = False
_PURCHASE_TOKEN = re.compile(r'[A-Za-z0-9-]{16,64}')
_write_times = {}
_rate_lock = Lock()
_last_prune = 0


def _horizon_only(f):
    """Runs inside login_required, after request.current_user is set."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if FARM_CLOSED_BETA and request.current_user.get('role') != 'horizon':
            return jsonify({'ok': False, 'error': 'Farm is in closed testing.'}), 403
        return f(*args, **kwargs)
    return wrapper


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
@_horizon_only
def me():
    return jsonify(ok=True, **farm_db.get_me(request.current_user['username']))


@farm_bp.route('/shop', methods=['GET'])
@login_required
@_horizon_only
def shop():
    result = farm_db.get_shop(request.current_user['username'])
    # While Pet is closed, the XP guide must not tell other members about it.
    if pet_controller.PET_CLOSED_BETA and request.current_user.get('role') != 'horizon':
        result['xp_sources'] = [r for r in result['xp_sources'] if not r['kind'].startswith('pet_')]
    return jsonify(ok=True, **result)


@farm_bp.route('/prices', methods=['GET'])
@login_required
@_horizon_only
def prices():
    return jsonify(ok=True, **farm_db.get_price_board())


@farm_bp.route('/prices/history', methods=['GET'])
@login_required
@_horizon_only
def price_history():
    # Exact strings only: no sign, padding or list of days gets as far as a date.
    days = {str(n): n for n in cfg.PRICE_HISTORY_DAYS}.get(request.args.get('days', '7'))
    try:
        return jsonify(ok=True, **farm_db.get_price_history(request.args.get('crop'), days))
    except farm_db.FarmError as exc:
        return _err(exc.code, str(exc), exc.status, **exc.params)


@farm_bp.route('/warehouse', methods=['GET'])
@login_required
@_horizon_only
def warehouse():
    return jsonify(ok=True, **farm_db.get_warehouse(request.current_user['username']))


@farm_bp.route('/buy', methods=['POST'])
@login_required
@_horizon_only
def buy():
    owner = request.current_user['username']
    if not _allow_write(owner):
        return _err('RATE_LIMITED', 'Too many farm writes. Try again shortly.', 429)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _err('BAD_ITEM', 'Expected an item object.')
    # The page numbers every purchase; a repeat of a number never charges twice.
    token = data.get('token')
    if not isinstance(token, str) or not _PURCHASE_TOKEN.fullmatch(token):
        return _err('BAD_PURCHASE_TOKEN', 'Refresh the page and try again.')
    try:
        item_type = data.get('item_type')
        if item_type == 'plot':
            result = farm_db.buy_plot(owner, token)
        elif item_type == 'unlock':
            result = farm_db.unlock_crop(owner, data.get('crop'), token)
        elif item_type == 'fertilizer':
            result = farm_db.buy_fertilizer(owner, data.get('quantity', 1), token)
        else:
            return _err('BAD_ITEM', 'Unknown item type.')
    except farm_db.FarmError as exc:
        return _err(exc.code, str(exc), exc.status, **exc.params)
    return jsonify(ok=True, **result)


def _farm_write(handler):
    @wraps(handler)
    def wrapped():
        owner = request.current_user['username']
        if not _allow_write(owner):
            return _err('RATE_LIMITED', 'Too many farm writes. Try again shortly.', 429)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}
        try:
            return handler(owner, data)
        except farm_db.FarmError as exc:
            return _err(exc.code, str(exc), exc.status, **exc.params)
    return wrapped


def _daily_xp(owner, day):
    awarded = xp_db.award(owner, 'farm_daily', day, day=day)
    return {'farm_xp_awarded': awarded, 'xp_delta': xp_db.RULES['farm_daily'][0] if awarded else 0}


@farm_bp.route('/sell', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def sell(owner, data):
    return jsonify(ok=True, **farm_db.sell(owner, data.get('items')))


@farm_bp.route('/plant', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def plant(owner, data):
    return jsonify(ok=True, **farm_db.plant(owner, data.get('slot'), data.get('crop')))


@farm_bp.route('/uproot', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def uproot(owner, data):
    return jsonify(ok=True, **farm_db.uproot(owner, data.get('slot'), data.get('crop_seq')))


@farm_bp.route('/harvest', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def harvest(owner, data):
    result = farm_db.harvest(owner, data.get('slot'))
    return jsonify(ok=True, **result, **_daily_xp(owner, result['today']))


@farm_bp.route('/harvest_all', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def harvest_all(owner, data):
    # The body is ignored: the server decides which plots are ripe.
    result = farm_db.harvest_all(owner)
    return jsonify(ok=True, **result, **_daily_xp(owner, result['today']))


def _finish_theft(thief, owner, result, slot, crop):
    """After the commit: daily XP, and one merged notice to the owner however many
    plots were taken from. `slot` and `crop` are those of the first one."""
    log_id, now, day = result.pop('_log_id'), result.pop('_stolen_at'), result.pop('_day')
    xp = _daily_xp(thief, day)
    # A notification failure must not turn an already committed theft into a 500.
    try:
        if farm_db.should_notify_stolen(owner, thief, now, log_id):
            identity = farm_db._identities([thief]).get(thief, {})
            display, count = identity.get('display_name', 'Member'), result['gained']
            socketio.emit('farm_stolen', {'thief': thief, 'thief_display': display, 'count': count,
                          'slot': slot, 'crop': crop}, room=f'user_{owner}')
            taken = 'one crop' if count == 1 else f'{count} crops'
            _push_if_offline(owner, {'title': 'Farm · Arch Bay', 'body': f'{display} took {taken} from your farm.',
                             'url': '/farm', 'tag': f'farm-stolen-{thief}'}, sender=thief)
    except Exception:
        current_app.logger.exception('Farm stolen notification failed')
    return jsonify(ok=True, **result, **xp)


@farm_bp.route('/steal', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def steal(thief, data):
    owner = data.get('owner')
    result = farm_db.steal(thief, owner, data.get('slot'))
    return _finish_theft(thief, owner, result, data['slot'], result['crop'])


@farm_bp.route('/steal_all', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def steal_all(thief, data):
    # Only the owner is read: the server decides which plots can be taken from.
    owner = data.get('owner')
    result = farm_db.steal_all(thief, owner)
    first = result['stolen'][0]
    return _finish_theft(thief, owner, result, first['slot'], first['crop'])


@farm_bp.route('/use_item', methods=['POST'])
@login_required
@_horizon_only
@_farm_write
def use_item(owner, data):
    if data.get('item_type') != 'fertilizer':
        return _err('BAD_ITEM', 'Unknown item type.')
    return jsonify(ok=True, **farm_db.use_fertilizer(owner, data.get('slot')))


@farm_bp.route('/friends', methods=['GET'])
@login_required
@_horizon_only
def friends():
    return jsonify(ok=True, **farm_db.friends_overview(request.current_user['username']))


@farm_bp.route('/u/<username>', methods=['GET'])
@login_required
@_horizon_only
def friend_farm(username):
    try:
        return jsonify(ok=True, **farm_db.friend_farm(request.current_user['username'], username))
    except farm_db.FarmError as exc:
        return _err(exc.code, str(exc), exc.status, **exc.params)


@farm_bp.route('/log', methods=['GET'])
@login_required
@_horizon_only
def log():
    return jsonify(ok=True, **farm_db.list_log(request.current_user['username'], request.args.get('limit', 50)))
