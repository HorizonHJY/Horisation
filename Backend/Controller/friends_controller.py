"""
friends_controller.py
Friend system REST API: requests, friendship, chat history, contact info.
"""

import os
from flask import Blueprint, request, jsonify
from .auth_controller import login_required
from .user_manager import user_manager
from . import market_db, r2_manager

friends_bp = Blueprint('friends', __name__, url_prefix='/api/friends')


def _enrich_user(u: dict) -> dict:
    return {
        'username':     u.get('username'),
        'display_name': u.get('display_name', u.get('username')),
        'avatar_url':   u.get('avatar_url'),
    }

def _with_sender_identity(reqs: list) -> list:
    """Attach display name and avatar for each request's sender.

    Applied to pushed requests as well as fetched ones. Without it a request
    that arrives over the socket renders as a bare username with no avatar
    until something re-fetches it, which looks like the notification "did not
    work" even though it did.
    """
    users = user_manager._load_users()
    for r in reqs:
        _, u = user_manager._find_user(users, r['from_user'])
        r['from_display'] = (u.get('display_name') or '').strip() if u else ''
        r['from_avatar']  = u.get('avatar_url') if u else None
    return reqs


@friends_bp.route('/users', methods=['GET'])
@login_required
def search_users():
    """Search users by username or display name (requires ?q= with 2+ chars)."""
    q = request.args.get('q', '').strip()
    if len(q) < 2:
        return jsonify({'ok': True, 'users': []})
    me      = request.current_user['username']
    results = user_manager.search_users(q)
    from Backend.Service.visibility import exclude_for
    excluded = exclude_for(me)
    hidden_users = excluded.hidden.get('user', set())
    filtered = [u for u in results if u['username'] != me and u.get('is_active', True)
                and u['username'] not in excluded.users and u['username'] not in hidden_users]
    return jsonify({'ok': True, 'users': [_enrich_user(u) for u in filtered]})


@friends_bp.route('/requests', methods=['POST'])
@login_required
def send_request():
    body    = request.get_json() or {}
    me      = request.current_user['username']
    to_user = body.get('to_user', '').strip()
    message = body.get('message', '').strip() or None

    if not to_user:
        return jsonify({'ok': False, 'error': 'to_user required'}), 400
    if to_user == me:
        return jsonify({'ok': False, 'error': 'Cannot add yourself'}), 400

    from Backend.Service.visibility import exclude_for
    if to_user in exclude_for(me).users:
        return jsonify({'ok': False, 'error': 'Interaction unavailable.', 'code': 'BLOCKED'}), 403

    users = user_manager._load_users()
    key, _ = user_manager._find_user(users, to_user)
    if key is None:
        return jsonify({'ok': False, 'error': 'User not found'}), 404

    if market_db.are_friends(me, to_user):
        return jsonify({'ok': False, 'error': 'Already friends'}), 400

    row = market_db.send_friend_request(me, to_user, message)
    if row is None:
        return jsonify({'ok': False, 'error': 'Request already pending'}), 400

    from .friends_socket import notify_friend_request
    # Push the same shape the snapshot endpoint returns, so a pushed request
    # renders identically to a fetched one.
    notify_friend_request(to_user, _with_sender_identity([dict(row)])[0])
    return jsonify({'ok': True, 'request': row}), 201


@friends_bp.route('/requests/pending', methods=['GET'])
@login_required
def get_pending():
    me   = request.current_user['username']
    reqs = _with_sender_identity(market_db.get_pending_requests(me))
    return jsonify({'ok': True, 'requests': reqs})


@friends_bp.route('/requests/sent', methods=['GET'])
@login_required
def get_sent():
    me = request.current_user['username']
    return jsonify({'ok': True, 'requests': market_db.get_sent_requests(me)})


@friends_bp.route('/requests/<req_id>', methods=['PUT'])
@login_required
def respond_request(req_id):
    me     = request.current_user['username']
    action = (request.get_json() or {}).get('action')
    if action not in ('accept', 'reject'):
        return jsonify({'ok': False, 'error': 'action must be accept or reject'}), 400

    from Backend.Service.visibility import exclude_for
    with market_db.Session() as s:
        row = s.query(market_db.FriendRequest).filter_by(id=req_id, to_user=me, status='pending').first()
        if row and row.from_user in exclude_for(me).users:
            return jsonify({'ok': False, 'error': 'Interaction unavailable.', 'code': 'BLOCKED'}), 403

    ok = market_db.respond_friend_request(req_id, me, accept=(action == 'accept'))
    if not ok:
        return jsonify({'ok': False, 'error': 'Request not found or not yours'}), 404

    if action == 'accept':
        from .friends_socket import notify_friend_accepted
        notify_friend_accepted(me, req_id)
    return jsonify({'ok': True})


@friends_bp.route('/list', methods=['GET'])
@login_required
def get_friends():
    """The caller's friends, for every list and picker that offers them.

    `display_name` goes through `_enrich_user`, which inherits the legacy user
    serializer's behaviour of substituting the username for a blank display
    name. Several screens (Friends, Profile) render it with no fallback of
    their own and would show an empty row if that changed, so it is left as
    is. `display_name_raw` is the name exactly as stored — `''` when the
    account never set one — for callers that must not render a login as a
    label: the bill friend picker feeds the chosen person straight into a
    ledger every member of that bill reads, so it uses the raw field and
    falls back to the neutral "Member" itself.

    `remark` is the caller's private name for that friend. No
    other read carries it; whatever other people will read keeps the
    friend's own name.
    """
    me      = request.current_user['username']
    friends = market_db.get_friends(me)
    remarks = market_db.get_friend_remarks(me)
    users   = user_manager._load_users()
    result  = []
    for username in friends:
        _, u = user_manager._find_user(users, username)
        if u:
            result.append({**_enrich_user(u),
                           'display_name_raw': market_db.db_display_name(username),
                           'remark': remarks.get(username, ''),
                           'contact_access': market_db.has_contact_access(me, username)})
    return jsonify({'ok': True, 'friends': result})


@friends_bp.route('/suggestions', methods=['GET'])
@login_required
def get_suggestions():
    # The viewer always comes from the session, never a query parameter.
    me = request.current_user['username']
    return jsonify({'ok': True, 'suggestions': market_db.get_friend_suggestions(me)})


@friends_bp.route('/conversations', methods=['GET'])
@login_required
def get_conversations():
    """The Chats list: every DM the caller is part of, newest first, with the
    other person's identity, whether they are a friend, the last line and the
    unread count. Non-friends included — that is the point of the list."""
    me      = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    blocked = exclude_for(me).users
    convos = market_db.get_conversations(me, hidden=exclude_for(me).hidden.get('private_message', set()))
    friends = set(market_db.get_friends(me))
    users   = user_manager._load_users()
    result  = []
    for c in convos:
        _, u = user_manager._find_user(users, c['username'])
        if not u:
            continue                      # a deleted account's room: nothing to open
        result.append({**_enrich_user(u), **c, 'is_friend': c['username'] in friends,
                       'blocked': c['username'] in blocked})
    return jsonify({'ok': True, 'conversations': result})


@friends_bp.route('/<username>', methods=['DELETE'])
@login_required
def unfriend(username):
    me = request.current_user['username']
    if not market_db.remove_friend(me, username):
        return jsonify({'ok': False, 'error': 'Not friends'}), 404
    return jsonify({'ok': True})


@friends_bp.route('/<username>/remark', methods=['PUT'])
@login_required
def set_remark(username):
    """Set the caller's private name for a friend; an empty one clears it."""
    remark = (request.get_json(silent=True) or {}).get('remark')
    if not isinstance(remark, str):
        return jsonify({'ok': False, 'error': 'remark must be text'}), 400
    remark = ' '.join(remark.split())
    if len(remark) > market_db.FRIEND_REMARK_MAX:
        return jsonify({'ok': False, 'error': f'At most {market_db.FRIEND_REMARK_MAX} characters.'}), 400
    if not market_db.set_friend_remark(request.current_user['username'], username, remark):
        return jsonify({'ok': False, 'code': 'NOT_FRIENDS', 'error': 'Not friends'}), 403
    return jsonify({'ok': True, 'remark': remark})


@friends_bp.route('/<username>/contact', methods=['GET'])
@login_required
def get_contact(username):
    me = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    if username in exclude_for(me).users:
        return jsonify({'ok': False, 'error': 'Interaction unavailable.', 'code': 'BLOCKED'}), 403
    if not market_db.are_friends(me, username):
        return jsonify({'ok': False, 'error': 'Not friends'}), 403
    u = market_db.db_get_user(username)
    if not u:
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    if not market_db.has_contact_access(me, username):
        return jsonify({'ok': False, 'error': 'No contact access. Send a contact request first.'}), 403
    return jsonify({
        'ok':          True,
        'phone':       u.get('phone', ''),
        'wechat':      u.get('wechat', ''),
        'address':     u.get('address', ''),
        'address2':    u.get('address2', ''),
        'postal_code': u.get('postal_code', ''),
    })


@friends_bp.route('/<username>/contact/request', methods=['POST'])
@login_required
def request_contact(username):
    """Ask a friend to show me their contact details.

    Besides the pending row and the notification, a `[sys:contact_request]`
    card lands in our chat so the question is answerable where the
    conversation is: the friend gets Accept / Deny on the card itself, and
    the answer folds back into the same card on both sides.
    """
    me = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    if username in exclude_for(me).users:
        return jsonify({'ok': False, 'error': 'Interaction unavailable.', 'code': 'BLOCKED'}), 403
    if username == me:
        return jsonify({'ok': False, 'error': 'That is you'}), 400
    if not market_db.are_friends(me, username):
        return jsonify({'ok': False, 'error': 'Not friends'}), 403
    users = user_manager._load_users()
    _, u  = user_manager._find_user(users, username)
    if not u:
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    row = market_db.send_contact_request(me, username)
    if row is None:
        return jsonify({'ok': False, 'error': 'Request already sent or approved'}), 400

    from .friends_socket import notify_contact_request, send_system_card
    req = _with_sender_identity([dict(row)])[0]
    notify_contact_request(username, req)
    msg = send_system_card(me, username, 'contact_request', {
        'request_id': row['id'],
        'from_user':  me,
        'from_name':  req['from_display'],
        'to_user':    username,
        'status':     'pending',
    })
    return jsonify({'ok': True, 'request': row, 'card': msg}), 201


@friends_bp.route('/<username>/contact/share', methods=['POST'])
@login_required
def share_contact(username):
    """Put MY contact into the chat with <username> as a `[sys:contact]` card.

    The body may name a scope — `all` (default: phone, WeChat, address lines
    and postal code, whatever is on file), `contact` (phone, WeChat) or
    `address` — and the server fills the card from the caller's own profile.
    Nothing the client sends is written into the card: whoever is logged in
    can only ever share themselves, and only the scope they picked. Works for
    any chat partner, friend or not (a buyer sharing a pick-up address is the
    common case).

    A share is a message, not a grant: the partner's "View contact" access is
    unchanged, and their pending request (if any) stays pending for an
    explicit Accept, which reveals everything the profile has.
    """
    me = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    if username in exclude_for(me).users:
        return jsonify({'ok': False, 'error': 'Interaction unavailable.', 'code': 'BLOCKED'}), 403
    if username == me:
        return jsonify({'ok': False, 'error': 'That is you'}), 400
    if not market_db.db_get_user(username):
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    body   = request.get_json(silent=True) or {}
    # A checked-field list wins over the legacy scope: the sender previews
    # exactly what leaves the profile. Only the caller's own fields are read.
    picked = body.get('fields')
    if picked is not None:
        allowed = {'phone', 'wechat', 'address', 'address2', 'postal_code'}
        if not isinstance(picked, list) or not picked:
            return jsonify({'ok': False, 'error': 'fields must be a non-empty list.'}), 400
        fields = [f for f in picked if f in allowed]
        if not fields:
            return jsonify({'ok': False, 'error': 'No shareable field selected.'}), 400
        scope = 'custom'
    else:
        scope  = body.get('scope', market_db.DEFAULT_CONTACT_CARD_SCOPE)
        fields = market_db.CONTACT_CARD_SCOPES.get(scope) if isinstance(scope, str) else None
        if not fields:
            return jsonify({'ok': False, 'error': 'scope must be all, contact or address'}), 400

    payload = market_db.build_contact_card(me, fields)
    if not payload['fields']:
        hint = 'Add your address in Profile first.' if scope == 'address' \
               else 'Add your phone, WeChat or address in Profile first.' if scope == 'all' \
               else 'Add your phone or WeChat in Profile first.'
        return jsonify({'ok': False, 'error': hint, 'code': 'NO_CONTACT'}), 400
    payload['scope'] = scope
    payload['owner_name'] = (request.current_user.get('display_name') or '').strip()

    from .friends_socket import send_system_card, _push_if_offline
    msg = send_system_card(me, username, 'contact', payload)
    _push_if_offline(username, {
        'title': f"{payload['owner_name'] or 'Someone'} · Arch Bay",
        'body':  'shared their contact',
        'url':   f'/friends?with={me}',
        'tag':   f'chat-{me}-{username}',
    }, sender=me)
    return jsonify({'ok': True, 'card': msg}), 201


@friends_bp.route('/contact/requests', methods=['GET'])
@login_required
def get_contact_requests():
    """Pending contact requests I need to respond to."""
    me   = request.current_user['username']
    reqs = _with_sender_identity(market_db.get_contact_requests_received(me))
    return jsonify({'ok': True, 'requests': reqs})


@friends_bp.route('/contact/sent', methods=['GET'])
@login_required
def get_contact_sent():
    """Contact requests I have sent (all statuses)."""
    me = request.current_user['username']
    return jsonify({'ok': True, 'requests': market_db.get_contact_requests_sent(me)})


@friends_bp.route('/unread', methods=['GET'])
@login_required
def get_unread():
    me       = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    by_friend = market_db.get_unread_counts(me, hidden=exclude_for(me).hidden.get('private_message', set()))
    return jsonify({'ok': True, 'total': sum(by_friend.values()), 'by_friend': by_friend})


@friends_bp.route('/notifications', methods=['GET'])
@login_required
def get_notifications():
    """Everything the badge and the banners need, in one round trip.

    The client asks for this when its socket connects and on a slow fallback
    timer. Socket events keep it current in between; this is what makes the
    state self-heal after a reconnect, rather than depending on having caught
    every event while the tab was asleep.
    """
    me        = request.current_user['username']
    from Backend.Service.visibility import exclude_for
    exclude   = exclude_for(me)
    by_friend = market_db.get_unread_counts(me, hidden=exclude.hidden.get('private_message', set()))
    by_group  = market_db.get_group_unread_counts(me, exclude)
    return jsonify({
        'ok': True,
        'unread': {'total': sum(by_friend.values()) + sum(by_group.values()),
                   'by_friend': by_friend, 'by_group': by_group},
        'friend_requests':  _with_sender_identity(market_db.get_pending_requests(me)),
        'contact_requests': _with_sender_identity(market_db.get_contact_requests_received(me)),
        'group_requests':   _with_sender_identity(market_db.get_owned_group_requests(me)),
    })


def _update_message(mid, **change):
    from Backend.Service.visibility import exclude_for
    from .friends_socket import emit_chat_update
    me  = request.current_user['username']
    msg = market_db.update_chat_message(mid, me, exclude_for(me), **change)
    if not msg:
        return jsonify({'ok': False, 'error': 'Message not found', 'code': 'MESSAGE_GONE'}), 404
    emit_chat_update(msg)
    return jsonify({'ok': True, 'message': msg})


@friends_bp.route('/messages/<mid>', methods=['DELETE'])
@login_required
def recall_message(mid):
    return _update_message(mid, recall=True)


@friends_bp.route('/messages/<mid>/reaction', methods=['PUT'])
@login_required
def react_to_message(mid):
    """Body: {emoji: one of market_db.REACTIONS | null}. null takes it back."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or body.get('emoji', '') not in (None, *market_db.REACTIONS):
        return jsonify({'ok': False, 'error': 'Unknown reaction'}), 400
    return _update_message(mid, emoji=body['emoji'])


@friends_bp.route('/<username>/read', methods=['POST'])
@login_required
def mark_read(username):
    me = request.current_user['username']
    ua, ub   = sorted([me, username])
    room_key = f'{ua}:{ub}'
    market_db.mark_chat_read(me, room_key)
    return jsonify({'ok': True})


@friends_bp.route('/<username>/history', methods=['DELETE'])
@login_required
def clear_history(username):
    """Empty this chat on my side only; the other person keeps it."""
    me = request.current_user['username']
    market_db.clear_chats(me, ':'.join(sorted([me, username])))
    return jsonify({'ok': True})


@friends_bp.route('/conversations', methods=['DELETE'])
@login_required
def clear_conversations():
    """The same for every private chat I have."""
    market_db.clear_chats(request.current_user['username'])
    return jsonify({'ok': True})


@friends_bp.route('/contact/shared', methods=['GET'])
@login_required
def get_contact_shared():
    """Approved contact requests I have shared (people who can currently see my contact)."""
    me   = request.current_user['username']
    reqs = market_db.get_contact_requests_approved(me)
    users = user_manager._load_users()
    for r in reqs:
        _, u = user_manager._find_user(users, r['from_user'])
        r['from_display'] = (u.get('display_name') or '').strip() if u else ''
        r['from_avatar']  = u.get('avatar_url') if u else None
    return jsonify({'ok': True, 'requests': reqs})


@friends_bp.route('/contact/requests/<int:req_id>', methods=['PUT'])
@login_required
def respond_contact(req_id):
    me     = request.current_user['username']
    action = (request.get_json() or {}).get('action')
    if action not in ('approve', 'decline', 'revoke'):
        return jsonify({'ok': False, 'error': 'action must be approve, decline, or revoke'}), 400
    from Backend.Service.visibility import exclude_for
    with market_db.Session() as s:
        row = s.query(market_db.ContactRequest).filter_by(id=req_id, to_user=me).first()
        if row and row.from_user in exclude_for(me).users:
            return jsonify({'ok': False, 'error': 'Interaction unavailable.', 'code': 'BLOCKED'}), 403
    if action == 'revoke':
        try:
            ok = market_db.revoke_contact_access(req_id, me)
        except ValueError as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400
        if not ok:
            return jsonify({'ok': False, 'error': 'Request not found or not yours'}), 404
        return jsonify({'ok': True})
    requester = market_db.respond_contact_request(req_id, me, accept=(action == 'approve'))
    if not requester:
        return jsonify({'ok': False, 'error': 'Request not found or not yours'}), 404

    from .friends_socket import notify_contact_resolved, send_system_card, _push_if_offline
    notify_contact_resolved(req_id, me, requester, action)

    resp = {'ok': True}
    # The answer goes into the chat as a card, so the requester sees it where
    # they asked. Accept hands over the contact card itself (the approval
    # already granted access, so this reveals exactly what /contact would);
    # decline is a small update that folds the request card to "declined".
    # The saved row rides back as `card` — `message` is the human warning
    # below, and a string there must never be mistaken for a chat row.
    if action == 'approve':
        card = market_db.build_contact_card(me, request_id=req_id)
        card['owner_name'] = (request.current_user.get('display_name') or '').strip()
        resp['card'] = send_system_card(me, requester, 'contact', card)
        _push_if_offline(requester, {
            'title': f"{card['owner_name'] or 'Someone'} · Arch Bay",
            'body':  'shared their contact with you',
            'url':   f'/friends?with={me}',
            'tag':   f'chat-{me}-{requester}',
        }, sender=me)
    else:
        responder = market_db.db_get_user(me) or {}
        resp['card'] = send_system_card(me, requester, 'contact_request_update', {
            'request_id':     req_id,
            'status':         'declined',
            'responder':      me,
            'responder_name': (responder.get('display_name') or '').strip(),
            'requester':      requester,
        })
    # Share gets through but both sides have nothing to reveal: tell the caller
    # so the UI can nudge instead of silently claiming success. Decline never
    # leaks contact state, so skip the check there.
    if action == 'approve':
        def _has_contact(username: str) -> bool:
            u = market_db.db_get_user(username) or {}
            return bool((u.get('phone') or '').strip() or (u.get('wechat') or '').strip())
        if not _has_contact(me) and not _has_contact(requester):
            resp['no_contact'] = True
            resp['message']    = 'Shared, but neither of you has a WeChat ID or phone number on file yet.'
    return jsonify(resp)


@friends_bp.route('/<username>/history', methods=['GET'])
@login_required
def get_history(username):
    """Return a page of chat history, newest batch first opens the chat.

    Query:
      limit  — rows per page, 1..200 (default 50)
      before — oldest id already shown; the server returns strictly older rows
    The response is `{ok, messages, has_more}` so the frontend can stop
    pulling at the top of the conversation.
    """
    me = request.current_user['username']
    try:
        limit = int(request.args.get('limit', 50))
    except (TypeError, ValueError):
        limit = 50
    before = request.args.get('before') or None
    from Backend.Service.visibility import exclude_for
    exclusion = exclude_for(me)
    page = market_db.get_chat_history(me, username, limit=limit, before_id=before,
                                     hidden=exclusion.hidden.get('private_message', set()))
    return jsonify({'ok': True, **page, 'blocked': username in exclusion.users})


# ── Chat image upload ─────────────────────────────────────────────────────────

_CHAT_IMG_EXTS     = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
_CHAT_IMG_MAX_SIZE = 5 * 1024 * 1024   # 5 MB – matches Market listing limit


@friends_bp.route('/chat/upload', methods=['POST'])
@login_required
def upload_chat_image():
    """Upload a single image for a private chat message.

    Returns {ok, url}. The frontend emits the image as a chat_send message
    whose content is `[img]<url>` so no schema change is needed; the chat
    pane renders that marker as an inline image. Size and extension caps
    match the rest of the site, with gif/webp added because stickers and
    reaction pictures are common in DMs.
    """
    f = request.files.get('image')
    if not f or not f.filename:
        return jsonify({'ok': False, 'error': 'No image provided.'}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in _CHAT_IMG_EXTS:
        return jsonify({'ok': False, 'error': 'Only JPEG, PNG, GIF, or WebP.'}), 400
    f.stream.seek(0, 2)
    size = f.stream.tell()
    f.stream.seek(0)
    if size > _CHAT_IMG_MAX_SIZE:
        return jsonify({'ok': False, 'error': 'Image exceeds 5 MB limit.'}), 400
    try:
        _, public_url = r2_manager.upload_image(f.stream, f.filename, prefix='chat')
    except Exception as e:
        return jsonify({'ok': False, 'error': f'Upload failed: {e}'}), 500
    return jsonify({'ok': True, 'url': public_url})
