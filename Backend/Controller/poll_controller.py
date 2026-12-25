"""
poll_controller.py
/api/polls/* and /api/admin/polls/* — Home feature voting. Thin: auth and
request parsing live here; every rule (one active poll, one ballot, one custom
option, hidden counts) lives in poll_db inside one transaction.

  GET    /api/polls/current               the active poll as I may see it
  POST   /api/polls/<id>/vote             {option_ids?: [], text?}  (or {option_id})

  GET    /api/admin/polls                 every poll with counts   (horizon)
  POST   /api/admin/polls                 {question, options:[2–6], multiple?, duration_hours?}  (horizon)
  POST   /api/admin/polls/<id>/close                               (horizon)
  DELETE /api/admin/polls/<id>                                     (horizon)

Failures are `{ok: false, code, error}`; `code` is the stable key the client
translates (`errors.<code>`). The username always comes from the session.
"""
from functools import wraps

from flask import Blueprint, jsonify, request

from Backend.Controller.auth_controller import login_required
from Backend.Controller import poll_db
from Backend.Controller.poll_db import PollError

polls_bp = Blueprint('polls', __name__, url_prefix='/api/polls')
admin_polls_bp = Blueprint('admin_polls', __name__, url_prefix='/api/admin/polls')


def _me() -> str:
    return request.current_user['username']


def _is_horizon() -> bool:
    return request.current_user.get('role') == 'horizon'


def _horizon_only(f):
    """403 everyone but the horizon role. Sits inside @login_required."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not _is_horizon():
            return jsonify({'ok': False, 'code': 'HORIZON_REQUIRED',
                            'error': 'Horizon role required'}), 403
        return f(*args, **kwargs)
    return wrapper


def _fail(exc: PollError):
    return jsonify({'ok': False, 'code': exc.code, 'error': exc.message}), exc.status


# ── Members ──────────────────────────────────────────────────────────────────

@polls_bp.route('/current', methods=['GET'])
@login_required
def current_poll():
    poll = poll_db.get_current(_me(), is_admin=_is_horizon())
    return jsonify({'ok': True, 'poll': poll})


@polls_bp.route('/<poll_id>/vote', methods=['POST'])
@login_required
def cast_vote(poll_id):
    data = request.get_json(silent=True) or {}
    option_ids = data.get('option_ids')
    text = data.get('text')
    if option_ids is None:
        # The single-choice body, still sent by clients loaded before multiple choice.
        option_ids = [] if data.get('option_id') is None else [data['option_id']]
    if not isinstance(option_ids, list) or not all(isinstance(o, str) for o in option_ids):
        return jsonify({'ok': False, 'code': 'OPTION_NOT_FOUND',
                        'error': 'That option does not belong to this poll.'}), 404
    if text is not None and not isinstance(text, str):
        return jsonify({'ok': False, 'code': 'CUSTOM_REQUIRED', 'error': 'Text is required.'}), 400
    try:
        poll = poll_db.vote(poll_id, _me(), option_ids=option_ids, custom_text=text,
                            is_admin=_is_horizon())
    except PollError as exc:
        return _fail(exc)
    return jsonify({'ok': True, 'poll': poll})


# ── Admin (horizon) ──────────────────────────────────────────────────────────

@admin_polls_bp.route('', methods=['GET'])
@login_required
@_horizon_only
def admin_list():
    return jsonify({'ok': True, 'polls': poll_db.list_polls(_me())})


@admin_polls_bp.route('', methods=['POST'])
@login_required
@_horizon_only
def admin_create():
    data = request.get_json(silent=True) or {}
    try:
        poll = poll_db.create_poll(data.get('question'), data.get('options'), _me(),
                                   duration_hours=data.get('duration_hours'),
                                   multiple=data.get('multiple'))
    except PollError as exc:
        return _fail(exc)
    return jsonify({'ok': True, 'poll': poll}), 201


@admin_polls_bp.route('/<poll_id>/close', methods=['POST'])
@login_required
@_horizon_only
def admin_close(poll_id):
    try:
        poll = poll_db.close_poll(poll_id, _me())
    except PollError as exc:
        return _fail(exc)
    return jsonify({'ok': True, 'poll': poll})


@admin_polls_bp.route('/<poll_id>', methods=['DELETE'])
@login_required
@_horizon_only
def admin_delete(poll_id):
    if not poll_db.delete_poll(poll_id):
        return jsonify({'ok': False, 'code': 'POLL_NOT_FOUND', 'error': 'Poll not found.'}), 404
    return jsonify({'ok': True})
