"""Report resolution and reversible, bidirectional user blocks."""
from datetime import datetime, timedelta

from flask import Blueprint, jsonify, request
from sqlalchemy.exc import IntegrityError

from Backend.Controller import market_db, market_task_db, moderation_db as db, places_db
from Backend.Controller.auth_controller import admin_required, login_required
from Backend.Service.stickers import clip, to_words

moderation_bp = Blueprint('moderation', __name__, url_prefix='/api/moderation')

# Model, author column, preview column. Usernames are identifiers, never previews.
_TARGETS = {
    'listing': (market_db.Listing, 'seller_username', 'title'),
    'wanted': (market_db.WantedListing, 'buyer_username', 'title'),
    'sublet': (market_db.Sublet, 'owner_username', 'apartment'),
    'task': (market_task_db.Task, 'poster_username', 'title'),
    'message': (market_db.Message, 'username', 'content'),
    'wall_post': (market_db.ProfileWallPost, 'author', 'content'),
    'private_message': (market_db.PrivateChatMessage, 'sender', 'content'),
    'group_message': (market_db.GroupMessage, 'sender', 'content'),
    'review': (market_db.Review, 'from_user', 'note'),
    'place_comment': (places_db.PlaceComment, 'username', 'text'),
    'user': (market_db.User, 'username', 'display_name'),
}


def _error(code, status=400):
    return jsonify(ok=False, code=code, error=code), status


def _target(kind, target_id):
    model, owner_field, preview_field = _TARGETS[kind]
    with market_db.Session() as session:
        row = (session.query(model).filter_by(username=target_id).first() if kind == 'user'
               else session.get(model, target_id))
        if not row:
            return None
        return {'owner': getattr(row, owner_field),
                'is_anonymous': kind == 'message' and bool(row.is_anonymous),
                'preview': to_words(clip(getattr(row, preview_field) or '', 80)),
                'room_key': getattr(row, 'room_key', None),
                'group_id': getattr(row, 'group_id', None),
                'profile_user': getattr(row, 'profile_user', None)}


def _scrub_report(report, target):
    # Missing message targets fail closed after deletion: the author stays private.
    if report['target_type'] == 'message' and (not target or target['is_anonymous']):
        report['target_owner'] = ''
        report['target_owner_display_name'] = ''
    return report


@moderation_bp.post('/reports')
@login_required
def create_report():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _error('INVALID_REPORT')
    kind, target_id, reason = (body.get(key) for key in ('target_type', 'target_id', 'reason'))
    note = body.get('note')
    if (not isinstance(kind, str) or kind not in _TARGETS
            or not isinstance(reason, str) or reason not in db.REPORT_REASONS
            or not isinstance(target_id, (str, int)) or isinstance(target_id, bool)
            or not str(target_id).strip() or len(str(target_id)) > 100
            or (note is not None and (not isinstance(note, str) or len(note) > 300))):
        return _error('INVALID_REPORT')
    target_id = str(target_id)
    target = _target(kind, target_id)
    if not target:
        return _error('TARGET_NOT_FOUND', 404)
    me = request.current_user['username']
    if kind == 'private_message' and me not in (target['room_key'] or '').split(':'):
        return _error('TARGET_NOT_FOUND', 404)
    if kind == 'group_message' and not market_db.is_group_member(target['group_id'], me):
        return _error('TARGET_NOT_FOUND', 404)
    if target['owner'] == me:
        return _error('SELF_REPORT')
    try:
        report = db.create_report(me, kind, target_id, target['owner'], reason, note)
    except IntegrityError:
        with db.Session() as session:
            duplicate = session.query(db.Report).filter_by(
                reporter=me, target_type=kind, target_id=target_id, status='open').first()
            if not duplicate:
                raise
        return _error('ALREADY_REPORTED', 409)
    return jsonify(ok=True, report=_scrub_report(report, target)), 201


@moderation_bp.get('/admin/reports')
@admin_required
def list_reports():
    status = request.args.get('status', 'open')
    if status not in (*db.REPORT_STATUSES, 'all'):
        return _error('INVALID_STATUS')
    try:
        limit = min(200, max(1, int(request.args.get('limit', 100))))
        offset = max(0, int(request.args.get('offset', 0)))
    except ValueError:
        return _error('INVALID_PAGINATION')
    reports = db.list_reports(status, limit, offset)
    now = datetime.utcnow()
    for report in reports:
        target = _target(report['target_type'], report['target_id'])
        report['target_preview'] = target['preview'] if target else ''
        report['age_hours'] = max(0, (now - datetime.fromisoformat(
            report['created_at'].removesuffix('Z'))).total_seconds() / 3600)
        report['overdue'] = report['status'] == 'open' and report['age_hours'] > db.REPORT_SLA_HOURS
        report['reporter_display_name'] = market_db.db_display_name(report['reporter']) or '用户'
        _scrub_report(report, target)
        if report.get('target_owner_display_name') != '':
            report['target_owner_display_name'] = market_db.db_display_name(report['target_owner']) or '用户'
    return jsonify(ok=True, reports=reports)


def _delete_content(kind, target_id, target):
    owner = target['owner']
    if kind == 'listing':
        from Backend.Controller.market_controller import _delete_one
        _delete_one(target_id, owner)
    elif kind == 'wanted':
        market_db.delete_wanted(target_id, owner)
    elif kind == 'sublet':
        from Backend.Controller import r2_manager
        keys = market_db.remove_sublet(target_id, owner)
        for key in keys or []:
            r2_manager.delete_image(key)
    elif kind == 'task':
        market_task_db.delete_task_db(target_id, owner)
    elif kind == 'message':
        market_db.delete_message(target_id, owner, is_admin=True)
    elif kind == 'wall_post':
        market_db.delete_wall_post(target['profile_user'], target_id, owner, is_admin=True)
    elif kind == 'group_message':
        market_db.delete_group_message(target['group_id'], target_id, owner, admin=True)
    elif kind == 'place_comment':
        places_db.delete_comment(target_id)
    else:  # No owner-side delete exists for private messages or reviews.
        model = _TARGETS[kind][0]
        with market_db.Session.begin() as session:
            session.query(model).filter_by(id=target_id).delete()


@moderation_bp.put('/admin/reports/<report_id>')
@admin_required
def resolve_report(report_id):
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or body.get('action') not in db.REPORT_ACTIONS:
        return _error('INVALID_ACTION')
    action = body['action']
    days = body.get('days', 7)
    if action == 'suspend' and (type(days) is not int or not 1 <= days <= 365):
        return _error('INVALID_DAYS')
    with db.Session() as session:
        row = session.get(db.Report, report_id)
        if not row:
            return _error('REPORT_NOT_FOUND', 404)
        report = db._report_dict(row)
    if report['status'] != 'open':
        return _error('REPORT_CLOSED', 409)
    kind, target_id, owner = (report[key] for key in ('target_type', 'target_id', 'target_owner'))
    if kind == 'user' and action not in ('ignore', 'suspend'):
        return _error('INVALID_ACTION')
    by = request.current_user['username']
    if action == 'suspend':
        if owner == 'horizon':
            return _error('ROOT_ACCOUNT', 403)
        with market_db.Session.begin() as session:
            user = session.query(market_db.User).filter_by(username=owner).first()
            if not user:
                return _error('TARGET_NOT_FOUND', 404)
            user.suspended_until = datetime.utcnow() + timedelta(days=days)
    elif action == 'hide':
        db.hide(kind, target_id, by, report_id)
    elif action == 'delete':
        target = _target(kind, target_id)
        if target:  # An already removed target still resolves the report.
            _delete_content(kind, target_id, target)
    resolved = db.resolve_report(report_id, action, by)
    if not resolved:
        return _error('REPORT_CLOSED', 409)
    return jsonify(ok=True, report=_scrub_report(resolved, _target(kind, target_id)))


@moderation_bp.route('/blocks/<username>', methods=['POST', 'DELETE'])
@login_required
def set_block(username):
    me = request.current_user['username']
    if username == me:
        return _error('SELF_BLOCK')
    if username == 'horizon':
        return _error('ROOT_ACCOUNT', 403)
    if request.method == 'POST':
        if not market_db.db_get_user(username):
            return _error('USER_NOT_FOUND', 404)
        db.block(me, username)
    else:
        db.unblock(me, username)
    return jsonify(ok=True)


@moderation_bp.get('/blocks')
@login_required
def list_blocks():
    blocks = db.list_blocks(request.current_user['username'])
    for row in blocks:
        row['display_name'] = market_db.db_display_name(row['username']) or '用户'
    return jsonify(ok=True, blocks=blocks)


@moderation_bp.get('/admin/reports/count')
@admin_required
def report_count():
    with db.Session() as session:
        query = session.query(db.Report).filter_by(status='open')
        return jsonify(ok=True, open=query.count(), overdue=query.filter(
            db.Report.created_at < datetime.utcnow() - timedelta(hours=db.REPORT_SLA_HOURS)).count())
