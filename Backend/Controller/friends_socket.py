"""
friends_socket.py
Socket.IO events: personal notification rooms, real-time chat, online presence.
"""

import json

from flask import session, request
from flask_socketio import join_room

from Backend.Controller.socketio_instance import (
    socketio, remember_connection, forget_connection, run_disconnect_hooks,
)
from Backend.Controller.user_manager import user_manager
from Backend.Controller import market_db
from Backend.Controller import online_registry


@socketio.on('connect')
def _on_connect_friends():
    """The app's single connect handler.

    python-socketio keys handlers by event name, so a second @socketio.on
    ('connect') anywhere would replace this one rather than run alongside it.
    Everything that needs to happen per connection happens here: join the
    personal notification room, and record the user for modules that cannot
    read the flask session from an eventlet socket context.
    """
    token = session.get('session_token')
    if token:
        user = user_manager.validate_session(token)
        if user:
            username = user['username']
            online_registry.mark_online(request.sid, username)
            remember_connection(request.sid, user)
            join_room(f'user_{username}')


@socketio.on('disconnect')
def _on_disconnect_friends():
    online_registry.mark_offline(request.sid)
    run_disconnect_hooks(request.sid)
    forget_connection(request.sid)


@socketio.on('friends_get_online')
def on_get_online():
    """Return list of currently connected usernames to the requester."""
    from flask_socketio import emit
    emit('online_list', {'online': online_registry.online_users()})


@socketio.on('chat_send')
def on_chat_send(data):
    sender = online_registry.username_for_sid(request.sid)
    if not sender:
        return
    from flask_socketio import emit
    to_user   = (data or {}).get('to_user', '').strip()
    content   = (data or {}).get('content', '').strip()
    # The sender tags its own compose so the echo can replace the pending
    # bubble instead of appending a duplicate one.
    client_id = (data or {}).get('client_id') or None
    if not content or not to_user:
        if client_id:
            emit('chat_error', {'message': 'Message is empty.', 'client_id': client_id})
        return
    if content.startswith('[sys:'):
        emit('chat_error', {'message': 'System cards can only be sent by the server.', 'client_id': client_id})
        return
    if len(content) > 1000:
        emit('chat_error', {'message': 'Message too long (max 1000 chars)', 'client_id': client_id})
        return

    # Existing sockets must not outlive a moderator suspension.
    if not user_manager.validate_session(session.get('session_token')):
        emit('chat_error', {'message': 'Session unavailable.', 'code': 'INVALID_SESSION', 'client_id': client_id})
        return
    from Backend.Controller.moderation_db import blocked_pairs
    if to_user in blocked_pairs(sender):
        emit('chat_error', {'message': 'Messaging unavailable.', 'code': 'BLOCKED', 'client_id': client_id})
        return

    ua, ub   = market_db._friend_pair(sender, to_user)
    room_key = f'{ua}:{ub}'
    from Backend.Service.visibility import exclude_for
    reply_to = data.get('reply_to')
    msg      = market_db.save_chat_message(room_key, sender, content, reply_to if isinstance(reply_to, str) else None,
                                           exclude_for(sender).hidden['private_message'])

    # Only the sender needs the client_id — the recipient has no pending bubble
    # to swap. Keeping it out of the recipient payload avoids leaking a tag
    # that is meaningful only to the author.
    sender_payload = dict(msg)
    if client_id:
        sender_payload['client_id'] = client_id
    socketio.emit('chat_message', sender_payload, room=f'user_{sender}')
    socketio.emit('chat_message', msg, room=f'user_{to_user}')

    # Web Push: only when the recipient has no live socket anywhere (any
    # worker, via the shared online registry). Fire-and-forget so a slow
    # push service can never block a chat send.
    if not online_registry.is_online(to_user):
        from Backend.Service.stickers import clip, to_words
        reader = market_db.db_get_user(to_user) or {}
        lang = reader.get('lang') or 'en'
        preview = (to_words(content, lang) if len(content) <= 80
                   else to_words(clip(content, 77), lang) + '...')
        user = market_db.db_get_user(sender) or {}
        display = (user.get('display_name') or '').strip() or 'Someone'
        _schedule_push(to_user, {
            'title': f'{display} · Arch Bay',
            'body':  preview,
            'url':   f'/friends?with={sender}',
            'tag':   f'chat-{sender}-{to_user}',
        }, sender=sender)


def emit_chat_update(msg: dict) -> None:
    """A message changed (reaction or recall): both sides replace their copy."""
    for username in msg['room_key'].split(':'):
        socketio.emit('chat_message_update', msg, room=f'user_{username}')


# ── Push helpers called from friends_controller ───────────────────────────────

def _schedule_push(username: str, payload: dict, *, sender: 'str | None' = None) -> None:
    """Fire-and-forget a Web Push on a background greenlet.

    pywebpush is a synchronous `requests` call; running it inline from a
    socket handler or an HTTP route couples chat latency to whatever the
    slowest registered push endpoint feels like doing today. Hand it off to
    socketio.start_background_task so the request path returns immediately.
    """
    def _run():
        try:
            from Backend.Controller.push_controller import notify_push
            notify_push(username, payload, sender=sender)
        except Exception:
            pass
    try:
        socketio.start_background_task(_run)
    except Exception:
        _run()


def _push_if_offline(to_user: str, payload: dict, *, sender: 'str | None' = None) -> None:
    """Publish a Web Push only when the recipient has no live socket."""
    if not online_registry.is_online(to_user):
        _schedule_push(to_user, payload, sender=sender)


def send_system_card(sender: str, to_user: str, kind: str, payload: dict) -> 'dict | None':
    """Write a server-authored `[sys:<kind>]` card into the pair's room and
    fan it out to both sides.

    This is the one way a `[sys:` message is produced on the friends side —
    `chat_send` refuses the prefix from clients, so a card in the history is
    always something the server decided to say. Returns the saved message so
    the HTTP caller can hand it back and the author's client can show it
    even when its socket is down. Blocked pairs emit chat_error and save nothing.
    """
    from Backend.Controller.moderation_db import blocked_pairs
    if to_user in blocked_pairs(sender):
        socketio.emit('chat_error', {'message': 'Messaging unavailable.', 'code': 'BLOCKED'},
                      room=f'user_{sender}')
        return None

    content  = f'[sys:{kind}]{json.dumps(payload, ensure_ascii=False)}'
    ua, ub   = market_db._friend_pair(sender, to_user)
    msg      = market_db.save_chat_message(f'{ua}:{ub}', sender, content)
    socketio.emit('chat_message', msg, room=f'user_{sender}')
    if to_user != sender:
        socketio.emit('chat_message', msg, room=f'user_{to_user}')
    return msg


def notify_friend_request(to_user: str, req_dict: dict) -> None:
    from Backend.Controller.moderation_db import blocked_pairs
    sender = req_dict.get('from_user')
    if sender and sender in blocked_pairs(to_user):
        return
    socketio.emit('friend_request_incoming', req_dict, room=f'user_{to_user}')
    _push_if_offline(to_user, {
        'title': f"{req_dict.get('from_display') or 'Someone'} 想加你为好友",
        'body':  (req_dict.get('message') or '发来了好友请求').strip(),
        'url':   '/friends',
        'tag':   f"friend-req-{req_dict.get('from_user', '')}-{to_user}",
    }, sender=sender)


def notify_contact_request(to_user: str, req_dict: dict) -> None:
    from Backend.Controller.moderation_db import blocked_pairs
    sender = req_dict.get('from_user')
    if sender and sender in blocked_pairs(to_user):
        return
    socketio.emit('contact_request_incoming', req_dict, room=f'user_{to_user}')
    _push_if_offline(to_user, {
        'title': f"{req_dict.get('from_display') or 'Someone'} 想交换联系方式",
        'body':  '发来了联系方式请求',
        'url':   f'/friends?with={sender}',
        'tag':   f"contact-req-{req_dict.get('from_user', '')}-{to_user}",
    }, sender=sender)


def notify_contact_resolved(req_id: int, responder: str, requester: str, action: str) -> None:
    """A contact request stopped being pending.

    Both sides are told: the requester so they learn the answer, and the
    responder so their *other* open tabs drop the pending banner instead of
    offering to answer something that is already answered.
    """
    from Backend.Controller.moderation_db import blocked_pairs
    if requester in blocked_pairs(responder):
        return
    payload = {'id': req_id, 'action': action, 'responder': responder, 'requester': requester}
    socketio.emit('contact_request_resolved', payload, room=f'user_{responder}')
    socketio.emit('contact_request_resolved', payload, room=f'user_{requester}')


def notify_friend_accepted(acceptor: str, req_id: str) -> None:
    with market_db.Session() as s:
        row = s.query(market_db.FriendRequest).filter_by(id=req_id).first()
        if row:
            from Backend.Controller.moderation_db import blocked_pairs
            if row.from_user in blocked_pairs(acceptor):
                return
            socketio.emit(
                'friend_accepted',
                {'from_user': acceptor},
                room=f'user_{row.from_user}',
            )


