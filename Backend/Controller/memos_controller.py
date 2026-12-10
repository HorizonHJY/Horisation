"""
memos_controller.py
Hormemo — per-user memos stored in SQLite (market.db via market_db.py).
"""

import re

from flask import Blueprint, request, jsonify
from .auth_controller import login_required
from .market_db import (
    get_memos, create_memo, get_memo_by_id,
    update_memo, complete_memo, delete_memo, get_memo_statistics,
    get_memo_lists, create_memo_list, update_memo_list, delete_memo_list,
)

memos_bp = Blueprint('memos', __name__, url_prefix='/api/memos')

_DUE_TIME = re.compile(r'^([01]\d|2[0-3]):[0-5]\d$')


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
    view       = request.args.get('view')      # today | tomorrow | week | planned | inbox | completed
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

    content = data.get('content', '').strip()
    if not content:
        return jsonify({'ok': False, 'error': 'Content is required'}), 400
    ok, due_time = _clean_due_time(data.get('due_time'))
    if not ok:
        return jsonify({'ok': False, 'error': 'due_time must be HH:MM', 'code': 'BAD_DUE_TIME'}), 400

    memo_id = create_memo(
        username=username,
        content=content,
        memo_type=data.get('type', 'general'),
        priority=data.get('priority', 'normal'),
        tags=data.get('tags', []),
        due_date=data.get('due_date'),
        due_time=due_time,
        list_id=data.get('list_id'),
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
    fields   = {k: data[k] for k in ('content', 'priority', 'tags', 'due_date', 'status', 'list_id') if k in data}
    if 'due_time' in data:
        ok, due_time = _clean_due_time(data['due_time'])
        if not ok:
            return jsonify({'ok': False, 'error': 'due_time must be HH:MM', 'code': 'BAD_DUE_TIME'}), 400
        fields['due_time'] = due_time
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
    if not complete_memo(memo_id, username):
        return jsonify({'ok': False, 'error': 'Memo not found'}), 404
    return jsonify({'ok': True, 'message': 'Memo marked as completed'})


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
