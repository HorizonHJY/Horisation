"""Guest-readable announcements, Horizon-only curation, per-user seen sync."""
from flask import Blueprint, jsonify, request

from Backend.Controller import announcement_db, market_db
from Backend.Controller.auth_controller import horizon_required, login_optional, login_required
from Backend.Controller.socketio_instance import socketio

announcements_bp = Blueprint('announcements', __name__, url_prefix='/api/announcements')
admin_announcements_bp = Blueprint('admin_announcements', __name__, url_prefix='/api/admin/announcements')


def _emit(event, payload, **kwargs):
    try:
        socketio.emit(event, payload, **kwargs)
    except Exception:
        # A disconnected socket must not undo a successful database write.
        pass


def _fail(exc):
    payload = {'ok': False, 'code': exc.code, 'error': exc.message}
    if exc.code in ('TITLE_TOO_LONG', 'BODY_TOO_LONG'):
        payload['params'] = {'max': 120 if exc.code == 'TITLE_TOO_LONG' else 1000}
    return jsonify(payload), exc.status


@announcements_bp.get('')
@login_optional
def member_list():
    user = request.current_user
    mark = market_db.ensure_seen_mark(user['username'], 'announcements') if user else None
    rows, count = announcement_db.list_visible(mark)
    return jsonify(ok=True, announcements=rows, unread_count=count, seen_at=announcement_db._iso(mark))


@announcements_bp.post('/seen')
@login_required
def mark_seen():
    username = request.current_user['username']
    mark = market_db.touch_seen_mark(username, 'announcements')
    payload = {'seen_at': announcement_db._iso(mark)}
    _emit('announcements_seen', payload, room=f'user_{username}')
    return jsonify(ok=True, **payload)


@admin_announcements_bp.get('')
@horizon_required
def admin_list():
    return jsonify(ok=True, announcements=announcement_db.list_all())


@admin_announcements_bp.post('')
@horizon_required
def admin_create():
    try:
        row = announcement_db.create(request.get_json(silent=True), request.current_user['username'])
    except announcement_db.AnnouncementError as exc:
        return _fail(exc)
    _emit('announcement_new', {'id': row['id']})
    return jsonify(ok=True, announcement=row), 201


@admin_announcements_bp.put('/<announcement_id>')
@horizon_required
def admin_edit(announcement_id):
    try:
        row = announcement_db.change(announcement_id, request.get_json(silent=True))
    except announcement_db.AnnouncementError as exc:
        return _fail(exc)
    return jsonify(ok=True, announcement=row)


@admin_announcements_bp.post('/<announcement_id>/archive')
@horizon_required
def admin_archive(announcement_id):
    try:
        row = announcement_db.change(announcement_id, action='archive')
    except announcement_db.AnnouncementError as exc:
        return _fail(exc)
    _emit('announcement_archived', {'id': announcement_id})
    return jsonify(ok=True, announcement=row)


@admin_announcements_bp.delete('/<announcement_id>')
@horizon_required
def admin_delete(announcement_id):
    try:
        announcement_db.change(announcement_id, action='delete')
    except announcement_db.AnnouncementError as exc:
        return _fail(exc)
    _emit('announcement_archived', {'id': announcement_id})
    return jsonify(ok=True)
