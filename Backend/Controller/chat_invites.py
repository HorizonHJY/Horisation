"""
chat_invites.py
Ask friends into something you are in, through the chat: a game room
(`game_invite_controller`), a bill (`bill_controller`), a group
(`groups_controller`). The one way an invite card is sent; each feature keeps
its own route, its own rules about who may ask, and its own card.
"""
from datetime import datetime, timedelta

from Backend.Controller import friends_socket, market_db, moderation_db

MAX_TO = 12                            # friends in one request
RESEND_AFTER = timedelta(minutes=10)   # the same friend, the same place
MAX_LATELY = 10                        # cards of one kind to one friend in that time


def valid_to(to):
    return isinstance(to, list) and 0 < len(to) <= MAX_TO and all(isinstance(u, str) for u in to)


def _asked_lately(me, to, kind, place):
    with market_db.Session() as s:
        M = market_db.PrivateChatMessage
        lately = [c for c, in s.query(M.content).filter(
            M.room_key == ':'.join(market_db._friend_pair(me, to)), M.sender == me,
            M.created_at > datetime.utcnow() - RESEND_AFTER,
            M.content.startswith(f'[sys:{kind}]'))]
    return len(lately) >= MAX_LATELY or any(f'"{place}"' in c for c in lately)


def send(user, to, kind, data, place, inside, text, text_zh):
    """Put a `[sys:<kind>]` card with `data` into the chat with each of `to`.

    `place` is the id in `data` that says where the invite leads, `inside` the
    usernames already there. False, and nothing sent, unless all are friends.
    Repeating it is harmless: a friend asked there a moment ago, or already
    there, gets no second card. Nor does someone behind a block, and the
    caller is not told."""
    me = user['username']
    friends = {u: market_db.are_friends(me, u) and market_db.db_get_user(u) for u in to}
    if not all(friends.values()):
        return False
    who = (user.get('display_name') or '').strip() or 'Someone'
    skip = {*inside, *moderation_db.blocked_pairs(me)}
    for username, friend in friends.items():
        if username in skip or _asked_lately(me, username, kind, place):
            continue
        friends_socket.send_system_card(me, username, kind, data)
        friends_socket._push_if_offline(username, {
            'title': f'{who} · Arch Bay',
            'body':  text_zh if friend.get('lang') == 'zh' else text,
            'url':   f'/friends?with={me}',
            'tag':   f'chat-{me}-{username}',
        }, sender=me)
    return True
