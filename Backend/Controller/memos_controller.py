"""
memos_controller.py
Hormemo — per-user memos stored in SQLite (market.db via market_db.py).
"""

import re
from datetime import date

from flask import Blueprint, request, jsonify
from .auth_controller import login_required
from .market_db import (
    MEMO_TYPES,
    get_memos, create_memo, get_memo_by_id,
    update_memo, complete_memo, delete_memo, get_memo_statistics,
    get_memo_lists, create_memo_list, update_memo_list, delete_memo_list,
)
from Backend.Service.recurrence import normalize_repeat

memos_bp = Blueprint('memos', __name__, url_prefix='/api/memos')

_DUE_TIME = re.compile(r'^([01]\d|2[0-3]):[0-5]\d$')
_DUE_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_PRIORITIES = ('low', 'normal', 'high')
_REPEAT_KEYS = ('repeat_kind', 'repeat_interval', 'repeat_days')


def _bad(code, message):
    return jsonify({'ok': False, 'error': message, 'code': code}), 400


def _clean_due_date(value):
    """Return (ok, normalised) for a due_date payload: None / '' clear it,
    otherwise exactly YYYY-MM-DD naming a real calendar day."""
    if value is None:
        return True, None
    if not isinstance(value, str):
        return False, None
    value = value.strip()
    if value == '':
        return True, None
    if not _DUE_DATE.match(value):
        return False, None
    try:
        date.fromisoformat(value)
    except ValueError:
        return False, None
    return True, value


def _clean_type(value):
    """Return (ok, slug). Missing / null falls back to 'general'."""
    if value is None or value == '':
        return True, 'general'
    if isinstance(value, str) and value in MEMO_TYPES:
        return True, value
    return False, None


def _clean_priority(value):
    if value is None or value == '':
        return True, 'normal'
    if isinstance(value, str) and value in _PRIORITIES:
        return True, value
    return False, None


def _clean_due_time(value):
    """Return (ok, normalised) for a due_time payload.

    None / '' clear the time (stored as NULL). Anything else must be exactly
    'HH:MM' in 24h form; the frontend's <input type="time"> emits that, so a
    different shape means a hand-made request and is rejected.
    """
    if value is None:
        return True, None
    if not isinstance(value, str):
        return False, None
    value = value.strip()
    if value == '':
        return True, None
    if not _DUE_TIME.match(value):
        return False, None
    return True, value


@memos_bp.route('/', methods=['GET'])
@login_required
def list_memos():
    username   = request.current_user['username']
    status     = request.args.get('status')
    memo_type  = request.args.get('type')
    priority   = request.args.get('priority')
    view       = request.args.get('view')      # today | tomorrow | week | planned | inbox | completed | grocery
    list_id    = request.args.get('list_id')   # '' means inbox (null list), None means no filter
    limit      = int(request.args.get('limit', 500))
    offset     = int(request.args.get('offset', 0))

    memos, total = get_memos(username, status=status, memo_type=memo_type,
                             priority=priority, view=view, list_id=list_id,
                             limit=limit, offset=offset)
    return jsonify({'ok': True, 'memos': memos, 'total_count': total})


@memos_bp.route('/', methods=['POST'])
@login_required
def create_memo_route():
    username = request.current_user['username']
    data     = request.get_json() or {}

    content = (data.get('content') or '').strip()
    if not content:
        return jsonify({'ok': False, 'error': 'Content is required'}), 400
    ok, memo_type = _clean_type(data.get('type'))
    if not ok:
        return _bad('BAD_TYPE', 'Unknown memo type')
    ok, priority = _clean_priority(data.get('priority'))
    if not ok:
        return _bad('BAD_PRIORITY', 'priority must be low, normal or high')
    ok, due_date = _clean_due_date(data.get('due_date'))
    if not ok:
        return _bad('BAD_DUE_DATE', 'due_date must be YYYY-MM-DD')
    ok, due_time = _clean_due_time(data.get('due_time'))
    if not ok:
        return _bad('BAD_DUE_TIME', 'due_time must be HH:MM')
    code, repeat = normalize_repeat(data, due_date)
    if code:
        return _bad(code, 'Invalid repeat settings')
    repeat_kind, repeat_interval, repeat_days = repeat

    memo_id = create_memo(
        username=username,
        content=content,
        memo_type=memo_type,
        priority=priority,
        tags=data.get('tags', []),
        due_date=due_date,
        due_time=due_time,
        list_id=data.get('list_id'),
        repeat_kind=repeat_kind,
        repeat_interval=repeat_interval,
        repeat_days=repeat_days,
    )
    return jsonify({'ok': True, 'message': 'Memo created successfully', 'memo_id': memo_id})


@memos_bp.route('/statistics', methods=['GET'])
@login_required
def memo_statistics():
    username = request.current_user['username']
    stats    = get_memo_statistics(username)
    return jsonify({'ok': True, 'statistics': stats})


@memos_bp.route('/<memo_id>', methods=['GET'])
@login_required
def get_memo_route(memo_id):
    username = request.current_user['username']
    memo     = get_memo_by_id(memo_id, username)
    if not memo:
        return jsonify({'ok': False, 'error': 'Memo not found'}), 404
    return jsonify({'ok': True, 'memo': memo})


@memos_bp.route('/<memo_id>', methods=['PUT'])
@login_required
def update_memo_route(memo_id):
    username = request.current_user['username']
    data     = request.get_json() or {}
    fields   = {k: data[k] for k in ('content', 'tags', 'status', 'list_id') if k in data}
    if 'type' in data:
        ok, memo_type = _clean_type(data['type'])
        if not ok:
            return _bad('BAD_TYPE', 'Unknown memo type')
        fields['type'] = memo_type
    if 'priority' in data:
        ok, priority = _clean_priority(data['priority'])
        if not ok:
            return _bad('BAD_PRIORITY', 'priority must be low, normal or high')
        fields['priority'] = priority
    if 'due_date' in data:
        ok, due_date = _clean_due_date(data['due_date'])
        if not ok:
            return _bad('BAD_DUE_DATE', 'due_date must be YYYY-MM-DD')
        fields['due_date'] = due_date
    if 'due_time' in data:
        ok, due_time = _clean_due_time(data['due_time'])
        if not ok:
            return _bad('BAD_DUE_TIME', 'due_time must be HH:MM')
        fields['due_time'] = due_time
    # Repeat settings are validated against the merged row (request over
    # stored), so clearing the date of a repeating memo or changing the
    # weekday set is checked the same way as on create.
    if 'due_date' in data or any(k in data for k in _REPEAT_KEYS):
        current = get_memo_by_id(memo_id, username)
        if not current:
            return jsonify({'ok': False, 'error': 'Memo not found'}), 404
        merged = {k: current[k] for k in _REPEAT_KEYS}
        merged.update({k: data[k] for k in _REPEAT_KEYS if k in data})
        effective_due = fields['due_date'] if 'due_date' in fields else current['due_date']
        code, repeat = normalize_repeat(merged, effective_due)
        if code:
            return _bad(code, 'Invalid repeat settings')
        fields['repeat_kind'], fields['repeat_interval'], fields['repeat_days'] = repeat
    if not update_memo(memo_id, username, **fields):
        return jsonify({'ok': False, 'error': 'Memo not found'}), 404
    return jsonify({'ok': True, 'message': 'Memo updated successfully'})


@memos_bp.route('/<memo_id>', methods=['DELETE'])
@login_required
def delete_memo_route(memo_id):
    username = request.current_user['username']
    if not delete_memo(memo_id, username):
        return jsonify({'ok': False, 'error': 'Memo not found'}), 404
    return jsonify({'ok': True, 'message': 'Memo deleted successfully'})


@memos_bp.route('/<memo_id>/complete', methods=['POST'])
@login_required
def complete_memo_route(memo_id):
    username = request.current_user['username']
    found, next_memo = complete_memo(memo_id, username)
    if not found:
        return jsonify({'ok': False, 'error': 'Memo not found'}), 404
    return jsonify({'ok': True, 'message': 'Memo marked as completed', 'next_memo': next_memo})


# ── Lists (projects) ────────────────────────────────────────────────────────

@memos_bp.route('/lists', methods=['GET'])
@login_required
def list_memo_lists():
    username = request.current_user['username']
    return jsonify({'ok': True, 'lists': get_memo_lists(username)})


@memos_bp.route('/lists', methods=['POST'])
@login_required
def create_memo_list_route():
    username = request.current_user['username']
    data     = request.get_json() or {}
    name     = (data.get('name') or '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Name is required'}), 400
    color    = data.get('color') or '#6b7280'
    lst      = create_memo_list(username, name=name, color=color)
    return jsonify({'ok': True, 'list': lst})


@memos_bp.route('/lists/<list_id>', methods=['PUT'])
@login_required
def update_memo_list_route(list_id):
    username = request.current_user['username']
    data     = request.get_json() or {}
    fields   = {k: data[k] for k in ('name', 'color', 'sort_order') if k in data}
    if 'name' in fields:
        fields['name'] = (fields['name'] or '').strip()
        if not fields['name']:
            return jsonify({'ok': False, 'error': 'Name is required'}), 400
    if not update_memo_list(list_id, username, **fields):
        return jsonify({'ok': False, 'error': 'List not found'}), 404
    return jsonify({'ok': True})


@memos_bp.route('/lists/<list_id>', methods=['DELETE'])
@login_required
def delete_memo_list_route(list_id):
    username = request.current_user['username']
    if not delete_memo_list(list_id, username):
        return jsonify({'ok': False, 'error': 'List not found'}), 404
    return jsonify({'ok': True})
