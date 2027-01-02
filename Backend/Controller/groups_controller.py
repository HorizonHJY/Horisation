"""
groups_controller.py
Group system REST API: create groups, add/remove members, group chat.
Independent concept — membership is NOT tied to friendship (add by username).

Blueprint: /api/groups
"""

from flask import Blueprint, request, jsonify, current_app
from .auth_controller import login_required, admin_required
from .user_manager import user_manager
from . import market_db, r2_manager

groups_bp = Blueprint('groups', __name__, url_prefix='/api/groups')


@groups_bp.errorhandler(market_db.GroupError)
def _group_error(error):
    return jsonify({'ok': False, 'error': str(error)}), error.status


def _body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise market_db.GroupError('JSON object required')
    return data


def _require_owner(gid, username):
    g = market_db.get_group(gid)
    if not g:
        raise market_db.GroupError('Group not found', 404)
    if g['owner'] != username:
        raise market_db.GroupError('Only the owner can manage this group', 403)
    return g


def _notify(username, event, payload):
    try:
        from .socketio_instance import socketio
        socketio.emit(event, payload, room=f'user_{username}')
    except Exception:
        current_app.logger.warning('Group notification delivery failed', exc_info=True)


def _push_if_offline(username, sender, payload):
    """Web Push for someone with no open tab; it never fails the request."""
    try:
        from . import online_registry
        from .socketio_instance import socketio
        if online_registry.is_online(username):
            return
        logger = current_app.logger

        def _push():
            try:
                from .push_controller import notify_push
                notify_push(username, payload, sender=sender)
            except Exception:
                logger.warning('Group push delivery failed', exc_info=True)

        socketio.start_background_task(_push)
    except Exception:
        current_app.logger.warning('Group push scheduling failed', exc_info=True)


def _tell_members(gid, me):
    """Only a nudge to ask again: what each member may see is worked out by the
    list and the unread count, so blocks need no second check here."""
    for member in market_db.get_group_members(gid):
        if member['username'] != me:
            _notify(member['username'], 'group_message', {'group_id': gid})


def _delete_cover_object(key):
    if key:
        try:
            if not r2_manager.delete_image(key):
                current_app.logger.warning('Group cover cleanup failed')
        except Exception:
            current_app.logger.warning('Group cover cleanup failed', exc_info=True)


def _enrich_user(u: dict) -> dict:
    return {
        'username':     u.get('username'),
        'display_name': (u.get('display_name') or '').strip(),
        'avatar_url':   u.get('avatar_url'),
    }


def _display_name_only(u):
    """Return the stored display_name verbatim (empty string stays empty).

    Never falls back to the username: the UI shows a localized neutral label
    when this is empty so a username never leaks into a public card or chat.
    """
    if not u:
        return ''
    return (u.get('display_name') or '').strip()


def _attach_owner_display(groups):
    """Add an owner_display field to each group dict in-place."""
    users = user_manager._load_users()
    for g in groups:
        _, u = user_manager._find_user(users, g.get('owner'))
        g['owner_display'] = _display_name_only(u)
    return groups


def _require_member(gid: str, username: str):
    """Return (member_dict, error_response) — error is None if OK."""
    g = market_db.get_group(gid)
    if not g:
        return None, (jsonify({'ok': False, 'error': 'Group not found'}), 404)
    if not market_db.is_group_member(gid, username):
        status = 404 if g['visibility'] == 'private' else 403
        return None, (jsonify({'ok': False, 'error': 'Group not found' if status == 404 else 'Not a group member'}), status)
    return True, None


@groups_bp.route('', methods=['GET'])
@login_required
def my_groups():
    me = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    groups = market_db.get_my_groups(me, exclude_for(me))
    _attach_owner_display(groups)
    users = user_manager._load_users()
    for g in groups:
        g['last_sender_display'] = _display_name_only(user_manager._find_user(users, g['last_sender'])[1])
    return jsonify({'ok': True, 'groups': groups})


@groups_bp.route('', methods=['POST'])
@login_required
def create_group():
    me = request.current_user['username']
    data = _body()
    name = data.pop('name', None)
    data.pop('owner', None)  # Ownership always comes from the authenticated session.
    g = market_db.create_group(name=name, owner=me, **data)
    _attach_owner_display([g])
    return jsonify({'ok': True, 'group': g}), 201


@groups_bp.route('/<gid>', methods=['GET'])
@login_required
def group_detail(gid):
    me = request.current_user['username']
    _, err = _require_member(gid, me)
    if err:
        return err
    g = market_db.get_group_preview(gid, me)
    members = market_db.get_group_members(gid)
    users = user_manager._load_users()
    for m in members:
        _, u = user_manager._find_user(users, m['username'])
        m['display_name'] = _display_name_only(u)
        m['avatar_url']   = u.get('avatar_url') if u else None
    g['members'] = members
    g['member_count'] = len(members)
    _attach_owner_display([g])
    return jsonify({'ok': True, 'group': g})


@groups_bp.route('/<gid>', methods=['PUT'])
@login_required
def update_group(gid):
    me = request.current_user['username']
    _require_owner(gid, me)
    g = market_db.update_group_settings(gid, me, _body())
    _attach_owner_display([g])
    return jsonify({'ok': True, 'group': g})


@groups_bp.route('/<gid>', methods=['DELETE'])
@login_required
def delete_group(gid):
    me = request.current_user['username']
    g = market_db.get_group(gid)
    if not g:
        return jsonify({'ok': False, 'error': 'Group not found'}), 404
    if not market_db.is_group_member(gid, me, role='owner'):
        return jsonify({'ok': False, 'error': 'Only the owner can delete the group'}), 403
    market_db.delete_group(gid)
    _delete_cover_object(g.get('cover_key'))
    return jsonify({'ok': True})


@groups_bp.route('/<gid>/members', methods=['POST'])
@login_required
def add_member(gid):
    me       = request.current_user['username']
    group = market_db.get_group(gid)
    if not group:
        return jsonify({'ok': False, 'error': 'Group not found'}), 404
    if not market_db.is_group_member(gid, me, role='owner'):
        return jsonify({'ok': False, 'error': 'Only the owner can add members'}), 403

    username = _body().get('username', '')
    if not isinstance(username, str):
        raise market_db.GroupError('username must be text')
    username = username.strip()
    if not username:
        return jsonify({'ok': False, 'error': 'username required'}), 400
    if username == me:
        return jsonify({'ok': False, 'error': 'Cannot add yourself'}), 400

    users = user_manager._load_users()
    key, u = user_manager._find_user(users, username)
    if key is None or not u.get('is_active', True):
        return jsonify({'ok': False, 'error': 'User not found or inactive'}), 404

    if not market_db.add_group_member(gid, username, owner=me):
        return jsonify({'ok': False, 'error': 'Already a member'}), 400
    _notify(username, 'group_added', {'gid': gid, 'name': group['name']})
    _, inviter = user_manager._find_user(users, me)
    _push_if_offline(username, me, {
        'title': group['name'],
        'body': f"{_display_name_only(inviter) or 'A member'} added you to a group.",
        'url': f'/groups?g={gid}',
        'tag': f'group-{gid}',
    })
    return jsonify({'ok': True, 'member': _enrich_user(u)}), 201


@groups_bp.route('/<gid>/invites', methods=['GET'])
@login_required
def invite_status(gid):
    """What an invite card needs to know now, for members and the people asked."""
    from . import moderation_db
    me = request.current_user['username']
    invite = market_db.get_group_invite(gid, me, moderation_db.blocked_pairs(me))
    if not invite:
        return jsonify({'ok': False, 'code': 'GROUP_NOT_FOUND', 'error': 'Group not found'}), 404
    return jsonify({'ok': True, **invite})


@groups_bp.route('/<gid>/invites', methods=['POST'])
@login_required
def invite_friends(gid):
    """Ask friends in with a card in the chat; they join by saying yes. `{to: [username]}`."""
    from . import chat_invites, moderation_db
    me = request.current_user['username']
    to = _body().get('to')
    if not chat_invites.valid_to(to):
        return jsonify({'ok': False, 'code': 'INVALID_FIELDS', 'error': 'Some fields are invalid'}), 400
    _require_owner(gid, me)
    if not all(market_db.are_friends(me, u) for u in to):
        return jsonify({'ok': False, 'code': 'NOT_FRIENDS', 'error': 'You can only invite friends'}), 403
    # Saved before the card is sent: a card reads its invite as soon as it is on screen.
    group = market_db.invite_to_group(gid, me, set(to) - moderation_db.blocked_pairs(me))
    name = group['name']
    if not chat_invites.send(request.current_user, to, 'group_invite', {'group': gid, 'name': name}, gid, group['members'],
                             f'Invited you to the group {name}', f'邀你加入群聊「{name}」'):
        return jsonify({'ok': False, 'code': 'NOT_FRIENDS', 'error': 'You can only invite friends'}), 403
    return jsonify({'ok': True})


@groups_bp.route('/<gid>/members/<username>', methods=['DELETE'])
@login_required
def remove_member(gid, username):
    me = request.current_user['username']
    if not market_db.get_group(gid):
        return jsonify({'ok': False, 'error': 'Group not found'}), 404

    # Either owner kicks someone, or a member leaves themselves
    is_owner  = market_db.is_group_member(gid, me, role='owner')
    is_self   = (username == me)
    if not (is_owner or is_self):
        return jsonify({'ok': False, 'error': 'Not allowed'}), 403
    if is_owner and username == me:
        return jsonify({'ok': False, 'error': 'Owner must delete the group to leave'}), 400

    if username != me and not market_db.is_group_member(gid, username):
        return jsonify({'ok': False, 'error': 'User is not a member'}), 404

    if not market_db.remove_group_member(gid, username):
        return jsonify({'ok': False, 'error': 'Owner cannot be removed; delete the group instead'}), 400
    return jsonify({'ok': True})


@groups_bp.route('/<gid>/messages', methods=['GET'])
@login_required
def get_messages(gid):
    me = request.current_user['username']
    _, err = _require_member(gid, me)
    if err:
        return err
    from Backend.Service.visibility import exclude_for
    excluded = exclude_for(me)
    msgs = [m for m in market_db.get_group_messages(gid, after=request.args.get('after'))
            if excluded.allows('group_message', m['id'], m['sender'])]
    market_db.add_message_context(market_db.GroupMessage, gid, msgs,
        lambda mid, sender: excluded.allows('group_message', mid, sender), excluded.users)
    users = user_manager._load_users()
    for m in msgs:
        _, u = user_manager._find_user(users, m['sender'])
        m['sender_display'] = _display_name_only(u)
        m['sender_avatar']  = u.get('avatar_url') if u else None
        if m['reply_to']:
            m['reply_to']['sender_display'] = _display_name_only(
                user_manager._find_user(users, m['reply_to']['sender'] or '')[1])
    return jsonify({'ok': True, 'messages': msgs})


@groups_bp.route('/<gid>/messages', methods=['POST'])
@login_required
def send_message(gid):
    me = request.current_user['username']
    _, err = _require_member(gid, me)
    if err:
        return err
    content, reply_to = _body().get('content', ''), _body().get('reply_to')
    if not isinstance(content, str):
        raise market_db.GroupError('content must be text')
    if reply_to is not None and not isinstance(reply_to, str):
        raise market_db.GroupError('reply_to must be a message id')
    content = content.strip()
    if not content:
        return jsonify({'ok': False, 'error': 'content required'}), 400
    if len(content) > 1000:
        return jsonify({'ok': False, 'error': 'content too long (max 1000)'}), 400
    from Backend.Service.content_filter import check
    if check(content):
        return jsonify({'ok': False, 'error': 'Content is not allowed.', 'code': 'CONTENT_BLOCKED'}), 422
    m = market_db.post_group_message(gid, me, content, reply_to)
    _tell_members(gid, me)
    from Backend.Service.visibility import exclude_for
    excluded = exclude_for(me)
    market_db.add_message_context(market_db.GroupMessage, gid, [m],
        lambda mid, sender: excluded.allows('group_message', mid, sender))
    if reply_to:
        _push_reply(gid, me, m)
    return jsonify({'ok': True, 'message': m}), 201


def _push_reply(gid, me, message):
    """An ordinary group message only counts as unread; an answer to you is also a push."""
    from Backend.Service.stickers import clip, to_words
    author = message['reply_to']['sender']
    if not author or author == me or not market_db.is_group_member(gid, author):
        return
    users = user_manager._load_users()
    name = _display_name_only(user_manager._find_user(users, me)[1])
    zh = (user_manager._find_user(users, author)[1] or {}).get('lang') == 'zh'
    text = to_words(clip(message['content'], 77), 'zh' if zh else 'en')
    _push_if_offline(author, me, {
        'title': market_db.get_group(gid)['name'],
        'body': f"{name or '有人'}回复了你：{text}" if zh else f"{name or 'Someone'} replied to you: {text}",
        'url': f'/groups?g={gid}',
        'tag': f'group-reply-{gid}',
    })


@groups_bp.route('/<gid>/messages/<mid>/reaction', methods=['PUT'])
@login_required
def react_to_message(gid, mid):
    """Body: {emoji: one of market_db.REACTIONS | null}. null takes it back."""
    from Backend.Service.visibility import exclude_for
    me = request.current_user['username']
    emoji = _body().get('emoji', '')
    if emoji not in (None, *market_db.REACTIONS):
        raise market_db.GroupError('Unknown reaction')
    market_db.react_to_group_message(gid, mid, me, emoji, exclude_for(me))
    _tell_members(gid, me)
    return jsonify({'ok': True})


@groups_bp.route('/<gid>/read', methods=['POST'])
@login_required
def mark_read(gid):
    me = request.current_user['username']
    _, err = _require_member(gid, me)
    if err:
        return err
    market_db.mark_group_read(gid, me)
    return jsonify({'ok': True})


@groups_bp.route('/lobby', methods=['GET'])
@login_required
def lobby():
    return jsonify({'ok': True, **_lobby_result()})


def _lobby_result(*, admin=False):
    try:
        page = int(request.args.get('page', '1'))
    except ValueError:
        raise market_db.GroupError('page must be a positive integer')
    if page < 1:
        raise market_db.GroupError('page must be a positive integer')
    category = request.args.get('category', '').strip()
    if category:
        category = market_db.validate_group_category(category)
    q = request.args.get('q', '').strip()
    if len(q) > 200:
        raise market_db.GroupError('q must be at most 200 characters')
    result = market_db.get_group_lobby(request.current_user['username'], category=category,
        q=q, page=page, admin=admin)
    _attach_owner_display(result.get('groups', []))
    return result


@groups_bp.route('/categories', methods=['GET'])
@login_required
def categories():
    return jsonify({'ok': True, 'categories': [dict(c) for c in market_db.GROUP_CATEGORIES]})


@groups_bp.route('/<gid>/preview', methods=['GET'])
@login_required
def preview(gid):
    g = market_db.get_group_preview(gid, request.current_user['username'])
    _attach_owner_display([g])
    return jsonify({'ok': True, 'group': g})


@groups_bp.route('/<gid>/cover', methods=['POST', 'DELETE'])
@login_required
def cover(gid):
    me = request.current_user['username']
    _require_owner(gid, me)
    if request.method == 'DELETE':
        old_key = market_db.set_group_cover(gid, me, None, None)
        _delete_cover_object(old_key)
    else:
        file = request.files.get('cover')
        if not file or not file.filename:
            raise market_db.GroupError('cover file required')
        error = r2_manager.validate_image(file)
        if error:
            raise market_db.GroupError(error)
        try:
            key, url = r2_manager.upload_image(file.stream, file.filename, prefix='groups')
        except Exception:
            current_app.logger.exception('Group cover upload failed')
            return jsonify({'ok': False, 'error': 'Cover upload failed'}), 502
        try:
            old_key = market_db.set_group_cover(gid, me, key, url)
        except Exception:
            _delete_cover_object(key)
            raise
        _delete_cover_object(old_key)
    return jsonify({'ok': True, 'group': market_db.get_group_preview(gid, me)})


@groups_bp.route('/<gid>/join', methods=['POST', 'DELETE'])
@login_required
def join(gid):
    me = request.current_user['username']
    if request.method == 'DELETE':
        market_db.withdraw_group_request(gid, me)
        return jsonify({'ok': True, 'my_status': 'none'})
    data = request.get_json(silent=True, force=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise market_db.GroupError('JSON object required')
    from . import moderation_db
    blocked = moderation_db.blocked_pairs(me)
    if data.get('invited') and not market_db.get_group_invite(gid, me, blocked):
        raise market_db.GroupError('Group not found', 404)   # a used card must not turn into a request to join
    result = market_db.join_group(gid, me, data.get('message', ''), blocked)
    if result['my_status'] == 'pending':
        g = market_db.get_group(gid)
        if g:
            _notify(g['owner'], 'group_join_request', result['request'])
    return jsonify({'ok': True, **result}), 201


@groups_bp.route('/<gid>/requests', methods=['GET'])
@login_required
def requests_list(gid):
    rows = market_db.get_group_requests(gid, request.current_user['username'])
    users = user_manager._load_users()
    for row in rows:
        _, user = user_manager._find_user(users, row['username'])
        row.update(_enrich_user(user or {'username': row['username']}))
    return jsonify({'ok': True, 'requests': rows})


@groups_bp.route('/<gid>/requests/<rid>', methods=['POST'])
@login_required
def decide(gid, rid):
    row = market_db.decide_group_request(gid, rid, request.current_user['username'], _body().get('action'))
    _notify(row['username'], 'group_join_request_resolved', row)
    return jsonify({'ok': True, 'request': row})


@groups_bp.route('/<gid>/messages/<mid>', methods=['DELETE'])
@login_required
def delete_message(gid, mid):
    me = request.current_user['username']
    market_db.delete_group_message(gid, mid, me, admin=user_manager.check_permission(me, 'admin'))
    _tell_members(gid, me)
    return jsonify({'ok': True})


@groups_bp.route('/<gid>/archive', methods=['POST'])
@login_required
def owner_archive(gid):
    market_db.archive_group(gid, request.current_user['username'])
    return jsonify({'ok': True})


@groups_bp.route('/admin/groups', methods=['GET'])
@admin_required
def admin_groups():
    return jsonify({'ok': True, **_lobby_result(admin=True)})


@groups_bp.route('/admin/groups/<gid>/archive', methods=['POST'])
@admin_required
def admin_archive(gid):
    market_db.archive_group(gid, request.current_user['username'], admin=True)
    return jsonify({'ok': True})
