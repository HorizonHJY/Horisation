"""
feedback_controller.py
Message board — all logged-in users can post, reply, and like messages.
"""

from flask import Blueprint, request, jsonify
from Backend.Controller.auth_controller import login_required, login_optional
from Backend.Controller import market_db, xp_db, mbti_db
from Backend.Service.zodiac import zodiac_for
from Backend.Service.visibility import exclude_for
from Backend.Service.content_filter import check as content_blocked
from Backend.Controller.user_manager import user_manager

# 老村民 起解锁配色 — 跳开硬编码 2，跟随 LEVELS 表在 xp_db 里的定义。
COLOR_MIN_LEVEL = 2

feedback_bp = Blueprint('feedback', __name__, url_prefix='/api/feedback')


def _build_author_map():
    users = user_manager._load_users()
    return {u.get('username'): u for u in users.values()}


def _enrich(messages, liked_set, author_map, badge_map=None):
    """Whitelist public author fields; cache badge lookups across a whole page."""
    if badge_map is None:
        badge_map = {}
    for m in messages:
        if m.get('is_anonymous'):
            m.update(avatar_url=None, mbti_type=None, mbti_label=None, zodiac=None)
            m['liked_by_me'] = m['id'] in liked_set
            _enrich(m.get('top_replies', []), liked_set, author_map, badge_map)
            if m.get('reply_to'):
                _enrich([m['reply_to']], liked_set, author_map, badge_map)
            continue
        username = m['username']
        author = author_map.get(username, {})
        if username not in badge_map:
            # The board is public even when viewed by the author or a friend.
            mbti = mbti_db.latest_visible(username, viewer=None, is_friend=False)
            badge_map[username] = {
                'mbti_type': mbti['type'] if mbti else None,     # four letters: the colour key
                'mbti_label': mbti['label'] if mbti else None,   # what the badge says, with -A / -T
                'zodiac': zodiac_for(author.get('birthday')) if author.get('zodiac_visible', True) else None,
            }
        m.update(badge_map[username])
        m['avatar_url'] = author.get('avatar_url')
        m['liked_by_me'] = m['id'] in liked_set
        _enrich(m.get('top_replies', []), liked_set, author_map, badge_map)
        if m.get('reply_to'):
            _enrich([m['reply_to']], liked_set, author_map, badge_map)


@feedback_bp.route('/messages', methods=['GET'])
@login_optional
def get_messages():
    page   = max(1, int(request.args.get('page', 1)))
    viewer = request.current_user['username'] if request.current_user else None
    result = market_db.get_messages(page=page, per_page=5, exclusion=exclude_for(viewer), viewer=viewer)
    me         = request.current_user['username'] if request.current_user else None
    author_map = _build_author_map()

    # Collect all ids to batch-check likes
    all_ids = []
    for m in result['messages']:
        all_ids.append(m['id'])
        all_ids.extend(r['id'] for r in m.get('top_replies', []))
    liked_set = market_db.get_liked_ids(me, all_ids) if me else set()

    _enrich(result['messages'], liked_set, author_map)

    can_color = False
    if me:
        can_color = xp_db.level_for(xp_db.get_xp(me))['level'] >= COLOR_MIN_LEVEL

    return jsonify({
        'ok': True,
        'colors': market_db.POST_COLORS,
        'can_color': can_color,
        'anon_left': max(0, market_db.ANON_DAILY_LIMIT - market_db.count_anonymous_messages_today(me)) if me else None,
        **result,
    })


@feedback_bp.route('/messages', methods=['POST'])
@login_required
def post_message():
    data    = request.get_json() or {}
    content = data.get('content', '').strip()
    if not content:
        return jsonify({'ok': False, 'error': 'Message cannot be empty.'}), 400
    if content_blocked(content):
        return jsonify(ok=False, code='CONTENT_BLOCKED', error='Content is not allowed.'), 422
    if len(content) > 500:
        return jsonify({'ok': False, 'error': 'Message too long (max 500 characters).'}), 400

    reply_to_id = data.get('reply_to_id') or None
    user        = request.current_user
    anonymous = data.get('anonymous', False)
    if not isinstance(anonymous, bool):
        return jsonify(ok=False, code='INVALID_JSON', error='anonymous must be a boolean.'), 400
    if reply_to_id:
        with market_db.Session() as db:
            parent = db.get(market_db.Message, reply_to_id)
            if parent and not exclude_for(user['username']).allows('message', parent.id, parent.username):
                return jsonify(ok=False, code='BLOCKED', error='Interaction is not allowed.'), 403

    # Only Lv2+ keeps a non-default color_key. Lower levels or an unknown key
    # fall back to 'default' silently — never a 400.
    raw_color = (data.get('color_key') or 'default').strip() or 'default'
    level     = xp_db.level_for(xp_db.get_xp(user['username']))['level']
    if not anonymous and level >= COLOR_MIN_LEVEL and raw_color in market_db.COLOR_KEYS:
        color_key = raw_color
    else:
        color_key = market_db.DEFAULT_COLOR_KEY

    try:
        message = market_db.post_message(
            username=user['username'],
            display_name=user['display_name'],
            content=content,
            reply_to_id=reply_to_id,
            color_key=color_key,
            anonymous=anonymous,
        )
    except market_db.AnonymousLimitReached:
        return jsonify(ok=False, code='ANON_LIMIT_REACHED',
                       error='Daily anonymous message limit reached.',
                       params={'max': market_db.ANON_DAILY_LIMIT}), 429
    _enrich([message], set(), {user['username']: user})
    return jsonify({'ok': True, 'message': message,
                    'anon_left': max(0, market_db.ANON_DAILY_LIMIT - market_db.count_anonymous_messages_today(user['username']))}), 201


@feedback_bp.route('/messages/<message_id>/replies', methods=['GET'])
@login_optional
def get_replies(message_id):
    viewer = request.current_user['username'] if request.current_user else None
    replies = market_db.get_replies(message_id, exclusion=exclude_for(viewer), viewer=viewer)
    me         = request.current_user['username'] if request.current_user else None
    author_map = _build_author_map()
    liked_set  = market_db.get_liked_ids(me, [r['id'] for r in replies]) if me else set()
    _enrich(replies, liked_set, author_map)
    return jsonify({'ok': True, 'replies': replies,
                    'anon_left': max(0, market_db.ANON_DAILY_LIMIT - market_db.count_anonymous_messages_today(me)) if me else None})


@feedback_bp.route('/messages/<message_id>/like', methods=['POST'])
@login_required
def like_message(message_id):
    me     = request.current_user['username']
    result = market_db.toggle_like(message_id, me)
    if result is None:
        return jsonify({'ok': False, 'error': 'Message not found.'}), 404
    return jsonify({'ok': True, **result})


@feedback_bp.route('/messages/<message_id>', methods=['DELETE'])
@login_required
def delete_message(message_id):
    user     = request.current_user
    is_admin = 'admin' in user.get('role_info', {}).get('permissions', [])
    ok       = market_db.delete_message(message_id, user['username'], is_admin)
    if not ok:
        return jsonify({'ok': False, 'error': 'Message not found or permission denied.'}), 404
    return jsonify({'ok': True})
