"""
tarot_controller.py
Three-card tarot spread — past, present, future — and its reading.

The deck itself is static data, but the draw happens here rather than in the
browser: a reading whose outcome can be inspected or re-rolled from devtools is
not a reading. `secrets` rather than `random` for the same reason — this is the
one thing the feature is for, so it should not be a predictable PRNG.

The card you touch is the card you get. /draw shuffles the whole deck on the
server and keeps the order there; the fan in the browser is laid out in the
static deck order, so a seat says nothing about which card sits under it.
/pick turns over the card at the seat you touched. The choice is real, and
still nobody can see or steer it from devtools.

The same rule reaches the AI reading. /draw hands back a reading_id; /reading
takes only that id. The three cards the model is told
about are the three the server drew, never three the client sent — or you
could change the spread and then ask.

Upright only for now; the deck file carries no reversed meanings.

Assets:
  images  metabismuth/tarot-json (MIT) — scans of the Rider-Waite-Smith deck,
          public domain in the US, not in the EU
  text    A. E. Waite, "The Pictorial Key to the Tarot" (1911), public domain
"""

import hashlib
import json
import os
import re
import logging
import secrets

from flask import Blueprint, jsonify, request

from Backend.Controller.auth_controller import login_required, login_optional, ai_consent_required
from Backend.Controller import friends_socket, market_db, moderation_db, tarot_db, xp_db
from Backend.Controller.socketio_instance import socketio
from Backend.Service.ai import ai, today_key
from Backend.Service.ai.prompts.tarot import MAX_DAILY_FOLLOWUP_CHARS, MAX_FOLLOWUP_CHARS, MAX_QUESTION_CHARS
from Backend.Service.ai import scope

log = logging.getLogger(__name__)

tarot_bp = Blueprint('tarot', __name__, url_prefix='/api/tarot')

POSITIONS = [
    {'key': 'past',    'label': 'Past',    'label_zh': '过去'},
    {'key': 'present', 'label': 'Present', 'label_zh': '现在'},
    {'key': 'future',  'label': 'Future',  'label_zh': '未来'},
]

_DECK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'tarot_deck.json')

_deck_cache = None

# Cards with an upgraded face, at frontend/public/tarot/upgraded/<id>.jpg. New
# art: drop the file there, its grey stand-in in silhouette/<id>.webp, and add
# its id here. Every other card shows the classic scan and is never a reward.
UPGRADED_FACES = (*(f'm{n:02d}' for n in range(22)),
                  *(f'{suit}{n:02d}' for suit in 'cswp' for n in range(1, 15)))
# Days of the streak that win a face, counted in rounds of seven: 3, 5, 7,
# then 10, 12, 14 and so on.
FACE_STREAK_DAYS = (3, 5, 7)

# Control characters other than newline/tab have no place in a question.
_CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')


def _deck() -> list:
    """Load the deck once and keep it — 78 static rows, read on every draw."""
    global _deck_cache
    if _deck_cache is None:
        with open(_DECK_PATH, encoding='utf-8') as f:
            _deck_cache = json.load(f)
    return _deck_cache


def _upgraded_img(card_id: str) -> str:
    return f'upgraded/{card_id}.jpg'


def _dress(username: str, cards: list) -> list:
    """The cards as this person sees them: `img` is the upgraded face where
    they have won it and use it. Stored spreads keep the classic `img`."""
    use = {f.card_id for f in tarot_db.list_faces(username) if f.in_use and f.card_id in UPGRADED_FACES}
    return [{**c, 'img': _upgraded_img(c['id'])} if c['id'] in use else c for c in cards]


def _me() -> tuple[str, str | None]:
    u = request.current_user
    return u['username'], u.get('role')


@tarot_bp.route('/deck', methods=['GET'])
@login_optional
def get_deck():
    """The whole deck, for laying out the fan of face-down cards."""
    deck = _deck()
    return jsonify({
        'ok': True,
        'count': len(deck),
        # The fan only needs identity and the image path; meanings ride along
        # so a drawn card never has to be fetched a second time.
        'cards': deck,
        'positions': POSITIONS,
    })


@tarot_bp.route('/draw', methods=['POST'])
@login_required
def draw():
    """Shuffle the deck and remember the order. Nothing is turned over yet.

    The client is never told the order — only a reading_id. Cards come out
    one at a time through /pick, at the seats the reader touches.

    Drawing is free and unmetered. The reading is what is rationed.
    """
    deck = _deck()
    if len(deck) < len(POSITIONS):
        return jsonify({'ok': False, 'error': 'Deck is incomplete.'}), 500

    order = [c['id'] for c in deck]
    secrets.SystemRandom().shuffle(order)
    username, _ = _me()
    reading_id = tarot_db.create_reading(username, order)

    return jsonify({'ok': True, 'reading_id': reading_id})


@tarot_bp.route('/pick', methods=['POST'])
@login_required
def pick():
    """Turn over the card at one seat of the shuffled fan.

    Body: { reading_id, seat } — seat is 0..77, the card's place in the fan.
    The card fills the next empty position (past, then present, then future).
    """
    body = request.get_json(silent=True) or {}
    rid = str(body.get('reading_id') or '').strip()
    seat = body.get('seat')
    if not rid or not isinstance(seat, int) or isinstance(seat, bool):
        return jsonify({'ok': False, 'error': 'reading_id and seat are required'}), 400

    username, _ = _me()
    row = tarot_db.get_reading(rid, username)
    if row is None or not row.deck_order_json:
        return jsonify({'ok': False, 'error': 'No such spread.'}), 404

    order = json.loads(row.deck_order_json)
    spread = json.loads(row.spread_json)
    if not 0 <= seat < len(order):
        return jsonify({'ok': False, 'error': 'No card at that seat.'}), 400
    if len(spread) >= len(POSITIONS):
        return jsonify({'ok': False, 'error': 'All three cards are already taken.'}), 409
    if any(e.get('seat') == seat for e in spread):
        return jsonify({'ok': False, 'error': 'That card is already taken.'}), 409

    by_id = {c['id']: c for c in _deck()}
    entry = {'position': POSITIONS[len(spread)], 'card': by_id[order[seat]], 'seat': seat}
    if not tarot_db.append_pick(rid, row.spread_json, spread + [entry]):
        return jsonify({'ok': False, 'error': 'Another pick landed first. Try again.'}), 409

    entry = {**entry, 'card': _dress(username, [entry['card']])[0]}
    return jsonify({'ok': True, 'pick': entry, 'done': len(spread) + 1 == len(POSITIONS)})


@tarot_bp.route('/reading', methods=['POST'])
@login_required
@ai_consent_required
def reading():
    """Interpret a spread the server drew.

    Body: { reading_id, question? }. A reading that already exists is returned
    as it is — a second click does not cost a second call.
    """
    body = request.get_json(silent=True) or {}
    rid = str(body.get('reading_id') or '').strip()
    if not rid:
        return jsonify({'ok': False, 'error': 'reading_id is required'}), 400

    username, role = _me()
    row = tarot_db.get_reading(rid, username)
    if row is None:
        return jsonify({'ok': False, 'error': 'No such spread.'}), 404

    if row.read_at is not None:
        return jsonify({'ok': True, 'reading': row.to_dict(include_spread=False), 'cached': True})

    spread = json.loads(row.spread_json)
    if len(spread) < len(POSITIONS):
        return jsonify({'ok': False, 'error': 'Take all three cards first.'}), 409

    question = body.get('question')
    if question is not None:
        question = _CONTROL.sub('', str(question)).strip()
        if len(question) > MAX_QUESTION_CHARS:
            return jsonify({'ok': False, 'error': f'Question is too long (max {MAX_QUESTION_CHARS} characters).'}), 400
        if not question:
            question = None
        # Out of scope or unlawful: answered here, before the model — no
        # tokens, no turn spent. The rules live in prompts/scope.md.
        screened = scope.screen(question)
        if screened:
            kind, reply = screened
            return jsonify({'ok': False, 'error': reply, 'error_kind': kind, 'retryable': False}), 422

    result = ai.run(
        feature='tarot',
        user=username,
        role=role,
        quota_key=f'user:{username}:tarot:{today_key()}',
        payload={'spread': spread, 'question': question},
    )

    if not result.ok:
        status = {'quota': 429, 'global_cap': 503, 'disabled': 503, 'config': 503}.get(result.error_kind, 502)
        return jsonify({
            'ok': False,
            'error': result.error,
            'error_kind': result.error_kind,
            # Failures that did not consume a turn say so, so the page can offer a retry.
            'retryable': result.error_kind in ('timeout', 'provider', 'rate_limit'),
            'quota': result.quota.as_dict() if result.quota else None,
        }), status

    tarot_db.save_interpretation(
        rid, question=question, raw=result.text, data=result.data,
        model=result.usage.model, prompt_version=result.prompt_version,
    )
    row = tarot_db.get_reading(rid, username)
    return jsonify({
        'ok': True,
        'reading': row.to_dict(include_spread=False),
        'quota': result.quota.as_dict(),
        'cached': False,
    })


# ── Daily card (今日一签) ─────────────────────────────────────────────────

def _face_status(username: str, day: str) -> dict:
    """Where this person stands with the upgraded faces today.

    `step`: the day of their streak within its round of seven, 0–7.
    `refs`: what today's flip still wins, for tarot_db.win_faces.
    `due`: turning today's card over wins one; False once it is face up.
    `next_in`: days until the next one after today.
    """
    streak = xp_db.streak_info(username, day)
    step = streak['streak_days'] % 7
    if step == 0 and streak['streak_days'] and streak['today_drawn']:
        step = 7
    paid = {f.ref for f in tarot_db.list_faces(username) + tarot_db.list_spares(username)}
    refs = ['first'] + ([day] if streak['today_drawn'] and step in FACE_STREAK_DAYS else [])
    refs = [r for r in refs if r not in paid]
    row = tarot_db.get_daily(username, day)
    due = bool(refs) and not (row and row.revealed_at)
    next_in = next(d - step for d in (*FACE_STREAK_DAYS, 7 + FACE_STREAK_DAYS[0]) if d > step)
    if 'first' in refs and not due:     # today was flipped before faces existed: tomorrow pays it
        next_in = 1
    return {'step': step, 'refs': refs, 'due': due, 'next_in': next_in}


def _daily_payload(row, by_id: dict) -> dict:
    """Shape the DB row for the home page, joining in img/name_zh from the deck."""
    card = _dress(row.username, [by_id[row.card_id]])[0] if row.card_id in by_id else {}
    status = _face_status(row.username, row.day)
    return {
        'day': row.day,
        'card': {
            'id': row.card_id,
            'name': row.card_name,
            'name_zh': card.get('name_zh'),
            'img': card.get('img'),
            'arcana': card.get('arcana'),
        },
        'upright': bool(row.upright),
        'text': row.text,
        'source': row.source,
        'revealed': row.revealed_at is not None,
        'faces': {'due': status['due'], 'step': status['step'], 'reward_days': FACE_STREAK_DAYS},
    }


def _daily_fallback_text(card: dict, upright: bool) -> str:
    """If the model fails, still ship a card. Short, generic, never alarmist."""
    name_zh = card.get('name_zh') or card['name']
    orient = '正位' if upright else '逆位'
    kw = (card.get('keywords_zh') or card.get('keywords') or '').strip()
    # First keyword only; the Chinese list uses 、 or ，, the English one commas.
    for sep in ('、', '，', ',', '.', '。'):
        if sep in kw:
            kw = kw.split(sep)[0].strip()
            break
    kw = kw.rstrip('。.') or ('当下的状态' if upright else '很容易忽略的一面')
    return (f"今日抽到{name_zh}（{orient}）。"
            f"这张牌在提示你关注：{kw}。")


@tarot_bp.route('/daily', methods=['GET'])
@login_required
def daily():
    """One card a day, same for the whole day, same person-by-person.

    The card is picked by the server from a hash of (username, day); the two
    sentences come from the model. A cached day returns at once and does not
    call the model. On a model failure we still return a card with a short
    fallback line so the home page never shows blank.
    """
    username, role = _me()
    day = today_key()

    deck = _deck()
    by_id = {c['id']: c for c in deck}

    cached = tarot_db.get_daily(username, day)
    if cached is not None:
        # Idempotent (ref = day): a reload after the row exists pays nothing twice.
        xp_db.award_daily_sign(username, day)
        return jsonify({'ok': True, 'cached': True, 'daily': _daily_payload(cached, by_id)})

    # Deterministic pick: same person, same day → same card. The first 8 bytes
    # pick the card; the 9th decides orientation. Hash with a per-feature tag
    # so a future daily feature does not land everyone on the same card.
    h = hashlib.sha256(f'tarot_daily:{username}:{day}'.encode('utf-8')).digest()
    idx = int.from_bytes(h[:8], 'big') % len(deck)
    upright = (h[8] % 2) == 0
    card = deck[idx]

    source = 'ai'
    text_ = None
    try:
        result = ai.run(
            feature='tarot_daily', user=username, role=role,
            quota_key=f'user:{username}:tarot_daily:{day}',
            payload={'card': card, 'upright': upright},
        )
        if result.ok and result.data and result.data.get('text'):
            text_ = str(result.data['text']).strip()[:400]
    except Exception:
        log.exception('tarot daily %s/%s crashed', username, day)

    if not text_:
        source = 'fallback'
        text_ = _daily_fallback_text(card, upright)

    row = tarot_db.set_daily(
        username, day,
        card_id=card['id'], card_name=card['name'],
        upright=upright, text_=text_, source=source,
    )
    xp_db.award_daily_sign(username, day)
    return jsonify({'ok': True, 'cached': False, 'daily': _daily_payload(row, by_id)})


@tarot_bp.route('/daily/reveal', methods=['POST'])
@login_required
def daily_reveal():
    """Turn today's card face up for this person on every device.

    The state is on the server so the phone, the laptop and the home-screen
    app agree; other open tabs hear it over the socket and flip at once.
    `won` is the upgraded faces this flip earned: one for the first flip ever,
    one on days 3, 5 and 7 of a streak. `spare` is set on a card they already
    had: the id to give it away with. Nothing is ever paid twice, and a
    repeated call names the same faces again: the client only repeats a flip
    whose answer it never got.
    404 before /daily has drawn today's card.
    """
    username, _role = _me()
    day = today_key()
    if tarot_db.get_daily(username, day) is None:
        return jsonify({'ok': False, 'code': 'DAILY_NOT_DRAWN',
                        'error': "Today's card has not been drawn yet"}), 404
    # Pay first: if this fails the card stays face down, and the client sends the flip again.
    tarot_db.win_faces(username, _face_status(username, day)['refs'], UPGRADED_FACES)
    row = tarot_db.reveal_daily(username, day)
    today = lambda f: f.ref in ('first', day) and f.created_at >= row.created_at    # noqa: E731
    won = [(f.card_id, None) for f in tarot_db.list_faces(username) if today(f)]
    won += [(f.card_id, f.id) for f in tarot_db.list_spares(username) if today(f) and not f.given_to]
    try:
        socketio.emit('tarot_daily_revealed', {'day': day}, room=f'user_{username}')
    except Exception:
        log.exception('tarot daily reveal push %s/%s failed', username, day)
    by_id = {c['id']: c for c in _deck()}
    return jsonify({
        'ok': True,
        'daily': _daily_payload(row, by_id),
        'won': [{**_face_payload(by_id[i]), 'spare': spare} for i, spare in won],
    })


# ── Upgraded faces (牌组) ─────────────────────────────────────────────────

def _face_payload(card: dict) -> dict:
    return {'id': card['id'], 'name': card['name'], 'name_zh': card['name_zh'],
            'img': card['img'], 'upgraded_img': _upgraded_img(card['id'])}


@tarot_bp.route('/faces', methods=['GET'])
@login_required
def faces():
    """Every card that has an upgraded face: which ones are won, which are in
    use, the ids of the `spares` to give away, and where the streak stands."""
    username, _role = _me()
    spares = {}
    for f in tarot_db.list_spares(username):
        if not f.given_to:
            spares.setdefault(f.card_id, []).append(f.id)
    status = _face_status(username, today_key())
    mine = {f.card_id: f.in_use for f in tarot_db.list_faces(username)}
    by_id = {c['id']: c for c in _deck()}
    return jsonify({
        'ok': True,
        'faces': [{**_face_payload(by_id[i]), 'won': i in mine, 'in_use': mine.get(i, False),
                   'spares': spares.get(i, []), **({} if i in mine else {'upgraded_img': None})}
                  for i in UPGRADED_FACES],
        'reward_days': FACE_STREAK_DAYS,
        'step': status['step'],
        'due': status['due'],
        'next_in': status['next_in'],
    })


@tarot_bp.route('/faces/<card_id>', methods=['PUT'])
@login_required
def use_face(card_id):
    """Body: { in_use: bool } — the upgraded face, or back to the classic one."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get('in_use'), bool):
        return jsonify({'ok': False, 'code': 'INVALID_JSON', 'error': 'in_use must be true or false'}), 400
    username, _role = _me()
    if not tarot_db.use_face(username, card_id, body['in_use']):
        return jsonify({'ok': False, 'code': 'FACE_NOT_WON', 'error': 'You have not won this face'}), 404
    return jsonify({'ok': True})


@tarot_bp.route('/spares/<int:spare_id>/give', methods=['POST'])
@login_required
def give_spare(spare_id):
    """Body: { to: username } — a friend. Theirs at once, and a card in the
    chat tells them. The id names one copy, so a repeated request gives nothing
    more and sends no second card."""
    me, _role = _me()
    body = request.get_json(silent=True)
    to = body.get('to') if isinstance(body, dict) else None
    if not isinstance(to, str) or not market_db.are_friends(me, to) or not market_db.db_get_user(to):
        return jsonify({'ok': False, 'code': 'NOT_FRIENDS', 'error': 'You can only give a card to a friend'}), 403
    if to in moderation_db.blocked_pairs(me):
        return jsonify({'ok': False, 'code': 'BLOCKED', 'error': 'Interaction unavailable.'}), 403
    card_id, new = tarot_db.give_spare(spare_id, me, to)
    if card_id is None:
        return jsonify({'ok': False, 'code': 'SPARE_GONE', 'error': 'You no longer have this spare card'}), 409
    if new:
        try:
            _tell_friend(me, to, next(c for c in _deck() if c['id'] == card_id))
        except Exception:       # the card is theirs already; only the message is lost
            log.exception('tarot gift card %s to %s failed', spare_id, to)
    return jsonify({'ok': True})


def _tell_friend(me: str, to: str, card: dict) -> None:
    friends_socket.send_system_card(me, to, 'tarot_gift', _face_payload(card))
    zh = (market_db.db_get_user(to) or {}).get('lang') == 'zh'
    who = (request.current_user.get('display_name') or '').strip() or 'Someone'
    friends_socket._push_if_offline(to, {
        'title': f'{who} · Arch Bay',
        'body':  f"送你一张塔罗牌：{card['name_zh']}" if zh else f"Gave you a tarot card: {card['name']}",
        'url':   f'/friends?with={me}',
        'tag':   f'chat-{me}-{to}',
    }, sender=me)


# ── Daily card follow-ups ────────────────────────────────────────────
# Let the home page become a short conversation about the day's card.
# Three questions per user per business day, same screen/quota/background
# path as the bazi follow-up.

DAILY_FOLLOWUP_LIMIT = 3
_DAY = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def _run_daily_followup(fid: str, username: str, role: str | None, payload: dict) -> None:
    try:
        result = ai.run(
            feature='tarot_daily_ask', user=username, role=role,
            quota_key=f'user:{username}:tarot_daily_ask:{today_key()}',
            payload=payload,
        )
    except Exception:
        log.exception('tarot daily follow-up %s crashed', fid)
        tarot_db.fail_daily_followup(fid, {'kind': 'crash',
                                           'error': '没有答上来，请换个说法再问一次。'})
        return
    if result.ok:
        tarot_db.answer_daily(fid, text_=result.data['answer'], model=result.usage.model,
                              prompt_version=result.prompt_version)
    else:
        tarot_db.fail_daily_followup(fid, {'kind': result.error_kind,
                                           'error': result.error or '没有答上来，请换个说法再问一次。'})


@tarot_bp.route('/daily/ask', methods=['POST'])
@login_required
@ai_consent_required
def daily_ask():
    """Body: { question }. A question about today's daily card.
    Answered in the background; poll GET /daily/followups/<id>.
    Three questions per user per local day."""
    q = _CONTROL.sub('', str((request.get_json(silent=True) or {}).get('question') or '')).strip()
    if not q:
        return jsonify({'ok': False, 'error': '请写下你的问题。'}), 400
    if len(q) > MAX_DAILY_FOLLOWUP_CHARS:
        return jsonify({'ok': False, 'error': f'问题太长了（最多 {MAX_DAILY_FOLLOWUP_CHARS} 字）。'}), 400

    username, role = _me()
    day = today_key()

    daily_row = tarot_db.get_daily(username, day)
    if daily_row is None:
        return jsonify({'ok': False, 'error': '请先抽今天的日签。',
                        'error_kind': 'no_daily'}), 409

    used = tarot_db.count_daily_followups(username, day)
    if used >= DAILY_FOLLOWUP_LIMIT:
        return jsonify({
            'ok': False,
            'error': '今天的追问次数用完了，明天再来。',
            'error_kind': 'daily_followup_limit',
            'quota': {'used': used, 'limit': DAILY_FOLLOWUP_LIMIT, 'remaining': 0, 'reset_at': day},
        }), 429

    # Out of scope or unlawful: answered here, before the model — kept as a
    # turn so the reader sees why, and still counts against the daily limit.
    screened = scope.screen(q)
    if screened:
        f = tarot_db.ask_daily_screened(username, day, q, screened[1], kind=screened[0])
        return jsonify({'ok': True, 'followup': f.to_dict(),
                        'quota': _daily_quota(username, day)})

    deck = _deck()
    by_id = {c['id']: c for c in deck}
    static = by_id.get(daily_row.card_id) or {}
    card = {
        'id': daily_row.card_id, 'name': daily_row.card_name,
        'name_zh': static.get('name_zh'),
        'keywords_zh': static.get('keywords_zh'),
        'keywords': static.get('keywords'),
        'description': static.get('description'),
    }
    history = [(f.question, f.answer) for f in tarot_db.list_daily_followups(username, day) if f.answer]
    payload = {
        'card': card,
        'upright': bool(daily_row.upright),
        'daily_text': daily_row.text,
        'history': history,
        'question': q,
    }
    f = tarot_db.ask_daily(username, day, q)
    socketio.start_background_task(_run_daily_followup, f.id, username, role, payload)
    return jsonify({'ok': True, 'followup': f.to_dict(),
                    'quota': _daily_quota(username, day)})


def _daily_quota(username: str, day: str) -> dict:
    used = tarot_db.count_daily_followups(username, day)
    return {
        'used': used,
        'limit': DAILY_FOLLOWUP_LIMIT,
        'remaining': max(0, DAILY_FOLLOWUP_LIMIT - used),
        'reset_at': day,
    }


@tarot_bp.route('/daily/followups', methods=['GET'])
@login_required
def daily_followups():
    """Today's follow-ups for the current user. Optional ?day=YYYY-MM-DD.
    Never exposes another user's rows."""
    username, _ = _me()
    day = (request.args.get('day') or '').strip() or today_key()
    if not _DAY.match(day):
        day = today_key()
    rows = tarot_db.list_daily_followups(username, day)
    return jsonify({
        'ok': True,
        'day': day,
        'followups': [f.to_dict() for f in rows],
        'quota': {
            'used': len(rows),
            'limit': DAILY_FOLLOWUP_LIMIT,
            'remaining': max(0, DAILY_FOLLOWUP_LIMIT - len(rows)),
            'reset_at': day,
        },
    })


@tarot_bp.route('/daily/followups/<fid>', methods=['GET'])
@login_required
def poll_daily_followup(fid):
    username, _ = _me()
    f = tarot_db.get_daily_followup(fid, username)
    if f is None:
        return jsonify({'ok': False, 'error': '没有这条提问。'}), 404
    return jsonify({'ok': True, 'followup': f.to_dict()})


@tarot_bp.route('/readings/<rid>/rating', methods=['POST'])
@login_required
def rate(rid):
    """How well did it fit — 1 to 5, and an optional line. Yours only; can be changed."""
    body = request.get_json(silent=True) or {}
    try:
        rating = int(body.get('rating'))
    except (TypeError, ValueError):
        return jsonify({'ok': False, 'error': 'rating must be 1–5'}), 400
    if not 1 <= rating <= 5:
        return jsonify({'ok': False, 'error': 'rating must be 1–5'}), 400
    note = body.get('note')
    if note is not None:
        note = _CONTROL.sub('', str(note)).strip()[:100] or None

    username, _ = _me()
    if not tarot_db.save_rating(rid, username, rating, note):
        return jsonify({'ok': False, 'error': 'No such reading.'}), 404
    return jsonify({'ok': True, 'rating': rating, 'note': note})


@tarot_bp.route('/readings', methods=['GET'])
@login_required
def history():
    """Your own interpreted readings, newest first. ?before=<iso> pages back."""
    username, _ = _me()
    before = request.args.get('before') or None
    try:
        limit = max(1, min(50, int(request.args.get('limit', 20))))
    except ValueError:
        limit = 20
    readings = tarot_db.list_readings(username, limit=limit, before=before)
    cards = iter(_dress(username, [e['card'] for r in readings for e in r['spread']]))
    for r in readings:
        r['spread'] = [{**e, 'card': next(cards)} for e in r['spread']]
    return jsonify({'ok': True, 'readings': readings})


# ── Follow-up questions ──────────────────────────────────────────────────────

def _run_followup(fid: str, username: str, role: str | None, payload: dict) -> None:
    try:
        result = ai.run(
            feature='tarot_ask', user=username, role=role,
            quota_key=f'user:{username}:tarot_ask:{today_key()}',
            payload=payload,
        )
    except Exception:
        log.exception('tarot follow-up %s crashed', fid)
        tarot_db.fail_followup(fid, {'kind': 'crash', 'error': '没有答上来，请换个说法再问一次。'})
        return
    if result.ok:
        tarot_db.answer(fid, text_=result.data['answer'], model=result.usage.model,
                        prompt_version=result.prompt_version)
    else:
        tarot_db.fail_followup(fid, {'kind': result.error_kind,
                                     'error': result.error or '没有答上来，请换个说法再问一次。'})


@tarot_bp.route('/readings/<rid>/ask', methods=['POST'])
@login_required
@ai_consent_required
def ask(rid):
    """Body: { question }. A question about a spread already read.
    Answered in the background; poll GET /followups/<id>."""
    q = _CONTROL.sub('', str((request.get_json(silent=True) or {}).get('question') or '')).strip()
    if not q:
        return jsonify({'ok': False, 'error': '请写下你的问题。'}), 400
    if len(q) > MAX_FOLLOWUP_CHARS:
        return jsonify({'ok': False, 'error': f'问题太长了（最多 {MAX_FOLLOWUP_CHARS} 字）。'}), 400

    username, role = _me()
    row = tarot_db.get_reading(rid, username)
    if row is None:
        return jsonify({'ok': False, 'error': '没有这次占卜。'}), 404
    if row.read_at is None:
        return jsonify({'ok': False, 'error': '先完成整体解读，再追问。'}), 409

    screened = scope.screen(q)
    if screened:
        f = tarot_db.ask_screened(rid, username, q, screened[1], kind=screened[0])
        return jsonify({'ok': True, 'followup': f.to_dict()})

    history = [(f.question, f.answer) for f in tarot_db.followups(rid) if f.answer]
    payload = {
        'spread': json.loads(row.spread_json),
        'reading': json.loads(row.reading_json) if row.reading_json else None,
        'reading_text': row.reading_raw,
        'history': history,
        'question': q,
    }
    f = tarot_db.ask(rid, username, q)
    socketio.start_background_task(_run_followup, f.id, username, role, payload)
    return jsonify({'ok': True, 'followup': f.to_dict()})


@tarot_bp.route('/followups/<fid>', methods=['GET'])
@login_required
def poll_followup(fid):
    username, _ = _me()
    f = tarot_db.get_followup(fid, username)
    if f is None:
        return jsonify({'ok': False, 'error': '没有这条提问。'}), 404
    return jsonify({'ok': True, 'followup': f.to_dict()})



@tarot_bp.route('/readings/<rid>/followups', methods=['GET'])
@login_required
def list_followups(rid):
    """The questions already asked about this spread, oldest first."""
    username, _ = _me()
    if tarot_db.get_reading(rid, username) is None:
        return jsonify({'ok': False, 'error': '没有这次占卜。'}), 404
    return jsonify({'ok': True, 'followups': [f.to_dict() for f in tarot_db.followups(rid)]})

