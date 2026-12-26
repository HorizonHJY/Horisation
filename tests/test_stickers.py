"""Cat stickers travel as [cat:<id>] inside ordinary message text."""
import hashlib
import re
from pathlib import Path

import pytest
from fontTools.ttLib import TTFont

from Backend.Controller import friends_socket, market_db
from Backend.Controller.socketio_instance import socketio
from Backend.Service.content_filter import check as content_blocked
from Backend.Service.stickers import NAMES, clip, to_words
from tests.test_moderation import api  # noqa: F401 - shared isolated app fixture

ROOT = Path(__file__).resolve().parents[1]


def frontend_names(lang):
    source = (ROOT / f'frontend/src/i18n/{lang}.js').read_text(encoding='utf-8')
    block = re.search(r'\n  "stickers": \{.*?"cat": \{(.*?)\}', source, re.S).group(1)
    return dict(re.findall(r'"([a-z]+)": "([^"]+)"', block))


def test_names_match_the_frontend_and_every_sticker_has_a_picture():
    listed = re.search(r'STICKERS = \[(.*?)\]',
                       (ROOT / 'frontend/src/lib/stickers.js').read_text(encoding='utf-8'), re.S)
    assert re.findall(r"'([a-z]+)'", listed.group(1)) == list(NAMES)
    assert frontend_names('en') == {k: v[0] for k, v in NAMES.items()}
    assert frontend_names('zh') == {k: v[1] for k, v in NAMES.items()}
    pictures = {p.stem for p in (ROOT / 'frontend/public/stickers/cat').glob('*.webp')}
    assert pictures == set(NAMES)


def test_the_composer_font_draws_these_pictures_in_this_order():
    source = (ROOT / 'frontend/src/lib/stickers.js').read_text(encoding='utf-8')
    first = int(re.search(r'FIRST_CHAR = (0x[0-9A-F]+)', source).group(1), 16)
    font = TTFont(ROOT / 'frontend/src/components/cat-stickers.woff')
    assert font.getBestCmap() == {first + i: sid for i, sid in enumerate(NAMES)}
    assert set(font['COLR'].ColorLayers) == set(NAMES)
    pictures = b''.join((ROOT / f'frontend/public/stickers/cat/{sid}.webp').read_bytes() for sid in NAMES)
    assert font['name'].getDebugName(3) == hashlib.sha256(pictures).hexdigest(), 'run scripts/build_sticker_font.py'


def test_words_replace_known_codes_only():
    assert to_words('hi [cat:cry]', 'en') == 'hi [Crying cat]'
    assert to_words('[cat:cry][cat:eat] 走', 'zh') == '[猫猫大哭][猫猫干饭] 走'
    for old in ('plain', '[cat:nope]', '[cat:CRY]', '[img]https://x.test/a.png', ''):
        assert to_words(old, 'zh') == old


def test_no_sticker_trips_the_word_filter():
    for sid in NAMES:
        assert not content_blocked(f'[cat:{sid}]')


@pytest.mark.parametrize('lang,words', [('zh', '[猫猫大哭]'), ('en', '[Crying cat]'), ('', '[Crying cat]')])
def test_push_shows_words_and_history_keeps_the_code(api, monkeypatch, lang, words):  # noqa: F811
    pushes = []
    monkeypatch.setattr(friends_socket.online_registry, 'is_online', lambda u: False)
    monkeypatch.setattr(friends_socket, '_schedule_push', lambda *a, **kw: pushes.append(a))
    with api.sessions() as db:
        db.query(market_db.User).filter_by(username='bob').first().lang = lang
        db.commit()
    api('GET', '/api/moderation/blocks')
    client = socketio.test_client(api.app, flask_test_client=api.client)
    # A plain cut at 77 characters would end this one with "[cat:cr...".
    for text in ('hi [cat:cry]', 'x' * 70 + '[cat:cry]' * 4):
        client.emit('chat_send', {'to_user': 'bob', 'content': text})
    client.disconnect()
    bodies = [str(a[1]) for a in pushes if a[0] == 'bob']
    assert len(bodies) == 2
    assert f'hi {words}' in bodies[0]
    assert not any('[cat:' in b for b in bodies)
    assert 'x' * 70 + '...' in bodies[1]
    stored = [m['content'] for m in api('GET', '/api/friends/bob/history').json['messages']]
    assert 'hi [cat:cry]' in stored


def test_clip_never_leaves_half_a_code():
    assert clip('abcdef', 3) == 'abc'
    assert clip('ab[cat:cry]', 5) == 'ab'
    assert clip('ab[cat:cry]cd', 11) == 'ab[cat:cry]'
    assert clip('[cat:cry][cat:eat]', 12) == '[cat:cry]'
    assert clip('', 200) == ''


def test_board_posts_replies_and_group_messages_keep_the_code(api):  # noqa: F811
    first = api('POST', '/api/feedback/messages', json={'content': 'x' * 195 + '[cat:cry]'}).json['message']
    assert first['content'].endswith('[cat:cry]')
    reply = api('POST', '/api/feedback/messages', user='bob',
                json={'content': '[cat:eat]', 'reply_to_id': first['id'], 'anonymous': True}).json['message']
    assert reply['content'] == '[cat:eat]'
    # A reply to a reply quotes it: the 200-character quote must not cut a code.
    long = api('POST', '/api/feedback/messages', user='bob',
               json={'content': 'x' * 195 + '[cat:cry]', 'reply_to_id': first['id']}).json['message']
    api('POST', '/api/feedback/messages', json={'content': 'ok', 'reply_to_id': long['id']})
    rows = api('GET', f"/api/feedback/messages/{first['id']}/replies").json['replies']
    quotes = [r['reply_to']['content'] for r in rows if r.get('reply_to')]
    assert quotes == ['x' * 195]

    group = api('POST', '/api/groups', json={'name': 'Lunch', 'category': 'food'}).json['group']
    api('POST', f"/api/groups/{group['id']}/messages", json={'content': '[cat:cool] 收到'})
    said = api('GET', f"/api/groups/{group['id']}/messages").json['messages']
    assert said[-1]['content'] == '[cat:cool] 收到'
