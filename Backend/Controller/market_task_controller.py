"""
market_task_controller.py
Flask Blueprint for the Task/Bounty board — a place to post errands,
grocery runs, airport pickups, and other tasks with a bounty (悬赏金额),
or to offer that kind of help (`kind='offer'`, where `bounty` is the fee).
"""

import math

from flask import Blueprint, request, jsonify
from Backend.Service.visibility import exclude_for

from Backend.Controller.auth_controller import login_required, login_optional
from Backend.Controller.market_task_db import (
    get_all_tasks, get_task, get_my_tasks,
    get_tasks_by_category, get_tasks_by_user,
    create_task, update_task, delete_task_db,
    mark_task_in_progress, mark_task_completed,
    close_offer, reopen_offer, TASK_KINDS, KIND_REQUEST,
    get_all_categories, get_task_statistics,
)

def _visible_tasks(tasks):
    user = request.current_user
    exclusion = exclude_for(user['username'] if user else None)
    return [t for t in tasks if exclusion.allows('task', t['id'], t['poster_username'])]


task_bp = Blueprint('market_tasks', __name__, url_prefix='/api/market/tasks')

TASK_CATEGORIES = [
    {'slug': 'grocery',      'label': '逛超市',   'icon': 'fa-shopping-basket',  'color': '#27ae60'},
    {'slug': 'airport',      'label': '接送机',   'icon': 'fa-plane-departure',  'color': '#2d7dd2'},
    {'slug': 'delivery',     'label': '跑腿代取',  'icon': 'fa-box',              'color': '#e67e22'},
    {'slug': 'pet',          'label': '遛狗/宠物',  'icon': 'fa-paw',             'color': '#8e44ad'},
    {'slug': 'moving',       'label': '搬家搬运',  'icon': 'fa-truck-moving',     'color': '#c0392b'},
    {'slug': 'tech_support', 'label': '技术支援',  'icon': 'fa-wrench',           'color': '#2c3e50'},
    {'slug': 'tutoring',     'label': '辅导/教学',  'icon': 'fa-chalkboard-teacher','color': '#16a085'},
    {'slug': 'other',        'label': '其他',      'icon': 'fa-ellipsis-h',       'color': '#7f8c8d'},
]


# Text limits follow the column sizes; description is TEXT, so its cap is ours.
TEXT_LIMITS = {'title': 200, 'description': 5000, 'location': 200, 'due_date': 50}
MAX_AMOUNT  = 100_000


def _err(code, message, status=400, **params):
    body = {'ok': False, 'code': code, 'error': message}
    if params:
        body['params'] = params
    return jsonify(body), status


def _bad_kind():
    return _err('BAD_KIND', f'Invalid kind. Must be one of: {", ".join(TASK_KINDS)}')


def _offer_not_found():
    return _err('TASK_NOT_FOUND', 'Task not found or permission denied.', 404)


def _json_object():
    """The request body as a dict, or None when it is not a JSON object."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _amount(value):
    """A bounty or fee as a float, or None. Infinity and NaN must never be
    stored: they serialize to invalid JSON and break the list for everyone."""
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return n if math.isfinite(n) and 0 <= n <= MAX_AMOUNT else None


def _bad_amount():
    return _err('AMOUNT_INVALID', f'The amount must be a number from 0 to {MAX_AMOUNT}.', max=MAX_AMOUNT)


def _too_long(fields):
    """The error for the first text field over its limit, or None."""
    def over(key):
        return len(fields.get(key) or '') > TEXT_LIMITS[key]
    if over('title'):
        return _err('TITLE_TOO_LONG', 'Title is too long.', max=TEXT_LIMITS['title'])
    if over('description'):
        return _err('DESCRIPTION_TOO_LONG', 'Description is too long.', max=TEXT_LIMITS['description'])
    if over('location'):
        return _err('LOCATION_TOO_LONG', 'Location is too long.', max=TEXT_LIMITS['location'])
    if over('due_date'):
        return _err('BAD_DUE_DATE', 'The due date must be a valid YYYY-MM-DD date.')
    return None


# ── Categories ───────────────────────────────────────────────────────────────

@task_bp.route('/categories', methods=['GET'])
@login_optional
def list_categories():
    """Return available task categories."""
    return jsonify({'ok': True, 'categories': TASK_CATEGORIES})


# ── List / Browse ────────────────────────────────────────────────────────────

@task_bp.route('/', methods=['GET'])
@login_optional
def list_tasks():
    """Return open tasks, optionally filtered by category, search and kind."""
    category = request.args.get('category', '').strip()
    search   = request.args.get('search', '').strip()
    kind     = request.args.get('kind', '').strip()
    if kind and kind not in TASK_KINDS:
        return _bad_kind()
    tasks = get_all_tasks(category=category, search=search, kind=kind)
    return jsonify({'ok': True, 'tasks': _visible_tasks(tasks)})


@task_bp.route('/<task_id>', methods=['GET'])
@login_optional
def get_task_route(task_id):
    task = get_task(task_id)
    if not task or not _visible_tasks([task]):
        return jsonify({'ok': False, 'error': 'Task not found.'}), 404
    return jsonify({'ok': True, 'task': task})


@task_bp.route('/my', methods=['GET'])
@login_required
def my_tasks():
    """Tasks posted by the current user."""
    username = request.current_user['username']
    tasks = get_my_tasks(username)
    return jsonify({'ok': True, 'tasks': _visible_tasks(tasks)})


@task_bp.route('/user/<username>', methods=['GET'])
@login_required
def user_tasks(username):
    """Open tasks by a specific user."""
    tasks = get_tasks_by_user(username)
    return jsonify({'ok': True, 'tasks': _visible_tasks(tasks)})


# ── Create ──────────────────────────────────────────────────────────────────

@task_bp.route('/', methods=['POST'])
@login_required
def create_task_route():
    username = request.current_user['username']

    data = _json_object()
    if data is None:
        return _err('INVALID_JSON', 'Send a valid JSON object.')

    title       = str(data.get('title', '')).strip()
    description = str(data.get('description', '')).strip()
    category    = str(data.get('category', 'other')).strip()
    location    = str(data.get('location', '')).strip()
    due_date    = str(data.get('due_date', '')).strip()
    # A client from before offers existed sends no kind and means a request.
    kind        = data.get('kind', KIND_REQUEST)
    if kind not in TASK_KINDS:
        return _bad_kind()

    bounty = _amount(data.get('bounty', 0))
    if bounty is None:
        return _bad_amount()

    if not title:
        return jsonify({'ok': False, 'error': 'Title is required.'}), 400
    if not description:
        return jsonify({'ok': False, 'error': 'Description is required.'}), 400
    too_long = _too_long({'title': title, 'description': description,
                          'location': location, 'due_date': due_date})
    if too_long:
        return too_long

    valid_slugs = {c['slug'] for c in TASK_CATEGORIES}
    if category not in valid_slugs:
        return jsonify({'ok': False, 'error': f'Invalid category. Must be one of: {", ".join(sorted(valid_slugs))}'}), 400

    task = create_task(
        poster_username=username,
        title=title,
        description=description,
        category=category,
        bounty=bounty,
        location=location or None,
        due_date=due_date or None,
        kind=kind,
    )
    return jsonify({'ok': True, 'task': task}), 201


# ── Update ──────────────────────────────────────────────────────────────────

@task_bp.route('/<task_id>', methods=['PUT'])
@login_required
def update_task_route(task_id):
    username = request.current_user['username']
    data     = _json_object()
    if data is None:
        return _err('INVALID_JSON', 'Send a valid JSON object.')

    fields = {}
    for key in ('title', 'description', 'category', 'location', 'due_date'):
        if key in data:
            val = str(data[key]).strip()
            if val:
                fields[key] = val

    too_long = _too_long(fields)
    if too_long:
        return too_long

    if 'bounty' in data:
        fields['bounty'] = _amount(data['bounty'])
        if fields['bounty'] is None:
            return _bad_amount()

    task = update_task(task_id, username, **fields)
    if not task:
        return jsonify({'ok': False, 'error': 'Task not found or permission denied.'}), 404
    return jsonify({'ok': True, 'task': task})


# ── Status changes ──────────────────────────────────────────────────────────

@task_bp.route('/<task_id>/in-progress', methods=['POST'])
@login_required
def mark_in_progress(task_id):
    """Mark a task as in-progress (assigned/taken). Poster sets this when someone takes the task."""
    username = request.current_user['username']
    ok = mark_task_in_progress(task_id, username)
    if not ok:
        return jsonify({'ok': False, 'error': 'Task not found or permission denied.'}), 404
    return jsonify({'ok': True})


@task_bp.route('/<task_id>/complete', methods=['POST'])
@login_required
def mark_completed(task_id):
    """Mark a task as completed (poster confirms)."""
    username = request.current_user['username']
    ok = mark_task_completed(task_id, username)
    if not ok:
        return jsonify({'ok': False, 'error': 'Task not found or permission denied.'}), 404
    return jsonify({'ok': True})


@task_bp.route('/<task_id>/close', methods=['POST'])
@login_required
def close_offer_route(task_id):
    """Take an offer off the board (poster only, open offers only)."""
    if not close_offer(task_id, request.current_user['username']):
        return _offer_not_found()
    return jsonify({'ok': True})


@task_bp.route('/<task_id>/reopen', methods=['POST'])
@login_required
def reopen_offer_route(task_id):
    """Put a closed offer back on the board (poster only)."""
    if not reopen_offer(task_id, request.current_user['username']):
        return _offer_not_found()
    return jsonify({'ok': True})


# ── Delete ──────────────────────────────────────────────────────────────────

@task_bp.route('/<task_id>', methods=['DELETE'])
@login_required
def delete_task(task_id):
    username = request.current_user['username']
    ok = delete_task_db(task_id, username)
    if not ok:
        return jsonify({'ok': False, 'error': 'Task not found or permission denied.'}), 404
    return jsonify({'ok': True})


# ── Statistics ──────────────────────────────────────────────────────────────

@task_bp.route('/stats', methods=['GET'])
@login_required
def task_stats():
    username = request.current_user['username']
    stats = get_task_statistics(username)
    return jsonify({'ok': True, 'stats': stats})
