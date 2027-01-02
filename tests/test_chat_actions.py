"""Quoted replies, reactions and recall, in private chat and in groups."""
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import friends_socket, groups_controller, market_db, moderation_db
from Backend.Controller.socketio_instance import socketio
from tests.test_moderation import api  # noqa: F401  (fixture)

ROOM = 'alice:bob'


def say(sender, content, reply_to=None):
    return market_db.save_chat_message(ROOM, sender, content, reply_to)


def history(api, user='alice', other='bob'):
    return {m['id']: m for m in api('GET', f'/api/friends/{other}/history', user=user).json['messages']}


def react(api, mid, emoji, user='alice'):
    return api('PUT', f'/api/friends/messages/{mid}/reaction', user=user, json={'emoji': emoji})


@pytest.fixture
def pushed(monkeypatch):
    """Every update that reaches a browser, as (event, room, payload)."""
    sent = []
    real = socketio.emit
    monkeypatch.setattr(socketio, 'emit', lambda event, payload=None, room=None, **kw: (
        sent.append((event, room, payload)), real(event, payload, room=room, **kw))[1])
    return sent


# ── private chat ──────────────────────────────────────────────────────────────

def test_private_reply_quotes_the_message_live_and_in_history(api, monkeypatch):
    first = say('bob', 'Dinner on Friday?')
    api('GET', '/api/friends/list')
    client = socketio.test_client(api.app, flask_test_client=api.client)
    client.emit('chat_send', {'to_user': 'bob', 'content': 'Yes', 'reply_to': first['id']})
    live = next(e['args'][0] for e in client.get_received() if e['name'] == 'chat_message')
    client.disconnect()
    quote = {'id': first['id'], 'sender': 'bob', 'content': 'Dinner on Friday?'}
    assert live['reply_to'] == quote and live['reactions'] == []
    assert history(api, 'bob', 'alice')[live['id']]['reply_to'] == quote


@pytest.mark.parametrize('reply_to', ['missing', 7, {'id': 'x'}, 'other-room'])
def test_private_reply_never_quotes_another_room(api, reply_to):
    secret = market_db.save_chat_message('bob:carol', 'carol', 'Secret')
    api('GET', '/api/friends/list')
    client = socketio.test_client(api.app, flask_test_client=api.client)
    client.emit('chat_send', {'to_user': 'bob', 'content': 'Hi',
                              'reply_to': secret['id'] if reply_to == 'other-room' else reply_to})
    live = next(e['args'][0] for e in client.get_received() if e['name'] == 'chat_message')
    client.disconnect()
    assert live['reply_to'] is None


def test_private_recall_blanks_the_text_everywhere(api, pushed):
    mine = say('alice', 'Wrong chat')
    answer = say('bob', 'What?', mine['id'])
    assert react(api, mine['id'], 'question', 'bob').status_code == 200
    assert api('DELETE', f"/api/friends/messages/{mine['id']}", user='bob').status_code == 404
    done = api('DELETE', f"/api/friends/messages/{mine['id']}")
    assert done.status_code == 200
    assert done.json['message']['content'] == '' and done.json['message']['reactions'] == []
    seen = history(api, 'bob', 'alice')
    assert seen[mine['id']]['deleted_at'] and seen[mine['id']]['content'] == ''
    assert seen[answer['id']]['reply_to'] == {'id': mine['id'], 'sender': None, 'content': None}
    updates = [(room, p['id'], p['content']) for event, room, p in pushed if event == 'chat_message_update']
    assert updates[-2:] == [('user_alice', mine['id'], ''), ('user_bob', mine['id'], '')]
    # Once is enough, and nothing more can be done to it.
    assert api('DELETE', f"/api/friends/messages/{mine['id']}").status_code == 404
    assert react(api, mine['id'], 'like', 'bob').json['code'] == 'MESSAGE_GONE'
    with market_db.Session() as s:   # kept for a report
        assert s.get(market_db.PrivateChatMessage, mine['id']).content == 'Wrong chat'


def test_private_recall_leaves_unread_and_the_chat_list(api):
    say('alice', 'Hello')
    slip = say('alice', 'Oops')
    assert market_db.get_unread_counts('bob') == {'alice': 2}
    api('DELETE', f"/api/friends/messages/{slip['id']}")
    assert market_db.get_unread_counts('bob') == {'alice': 1}
    chats = api('GET', '/api/friends/conversations', user='bob').json['conversations']
    assert [(c['username'], c['last_content']) for c in chats] == [('alice', 'Hello')]


def test_the_only_message_recalled_keeps_the_chat_without_its_text(api):
    slip = say('alice', 'Oops')
    api('DELETE', f"/api/friends/messages/{slip['id']}")
    chat, = api('GET', '/api/friends/conversations', user='bob').json['conversations']
    assert chat['username'] == 'alice' and not chat['last_content'] and not chat['unread']


def test_private_reaction_is_one_a_person(api):
    message = say('bob', 'Hello')
    assert react(api, message['id'], 'like').json['message']['reactions'] == [{'username': 'alice', 'emoji': 'like'}]
    react(api, message['id'], 'heart', 'bob')
    react(api, message['id'], 'question')
    assert {(r['username'], r['emoji']) for r in history(api)[message['id']]['reactions']} == {
        ('alice', 'question'), ('bob', 'heart')}
    for emoji in market_db.REACTIONS:
        assert react(api, message['id'], emoji).status_code == 200
    react(api, message['id'], None)
    assert history(api)[message['id']]['reactions'] == [{'username': 'bob', 'emoji': 'heart'}]
    assert market_db.get_unread_counts('bob') == {}   # a reaction is not a new message


def test_the_reactions_behind_the_plus_fit_the_column_and_are_the_only_ones(api):
    message = say('bob', 'Hello')
    size = market_db.MessageReaction.emoji.type.length
    assert len(set(market_db.REACTIONS)) == len(market_db.REACTIONS)
    assert max(map(len, market_db.REACTIONS)) <= size
    assert react(api, message['id'], '🔥').json['message']['reactions'] == [{'username': 'alice', 'emoji': '🔥'}]
    for other in ('hi', '', '🔥🔥', '👍', '👍🏽', '👨‍👩‍👧', ' 🔥', ['🔥'], 7):   # 👍 is stored as its id
        assert react(api, message['id'], other).status_code == 400
    assert history(api)[message['id']]['reactions'] == [{'username': 'alice', 'emoji': '🔥'}]


def test_private_actions_are_closed_to_everyone_else(api):
    message = say('alice', 'Hello')
    assert react(api, message['id'], 'fire').status_code == 400
    react(api, message['id'], 'like')
    for body in ({'json': [1]}, {'json': {}}, {'data': 'x'}):    # none of these takes the reaction back
        assert api('PUT', f"/api/friends/messages/{message['id']}/reaction", **body).status_code == 400
    assert history(api)[message['id']]['reactions']
    assert react(api, message['id'], 'like', 'carol').status_code == 404
    assert api('DELETE', f"/api/friends/messages/{message['id']}", user='carol').status_code == 404
    assert react(api, message['id'], 'like', None).status_code == 401
    card = say('alice', '[sys:contact]{}')
    assert api('DELETE', f"/api/friends/messages/{card['id']}").status_code == 404


def test_private_actions_follow_blocks_and_hidden_messages(api):
    message = say('alice', 'Hello')
    hidden = say('bob', 'Rude')
    answer = say('alice', 'Stop', hidden['id'])
    moderation_db.hide('private_message', hidden['id'], 'boss')
    assert react(api, hidden['id'], 'like').status_code == 404
    assert history(api)[answer['id']]['reply_to']['content'] is None
    api('POST', '/api/moderation/blocks/bob')
    assert react(api, message['id'], 'like', 'bob').status_code == 404
    # Taking your own words back always works.
    assert api('DELETE', f"/api/friends/messages/{message['id']}").status_code == 200


# ── groups ────────────────────────────────────────────────────────────────────

@pytest.fixture
def group(api):
    gid = api('POST', '/api/groups', json={'name': 'Hikers'}).json['group']['id']
    for name in ('bob', 'carol'):
        market_db.add_group_member(gid, name, owner='alice')

    def call(method, path, user='alice', **kw):
        return api(method, f'/api/groups/{gid}{path}', user=user, **kw)

    def send(content, user='alice', reply_to=None):
        return call('POST', '/messages', user, json={'content': content, 'reply_to': reply_to})

    def read(user='alice'):
        return {m['id']: m for m in call('GET', '/messages', user).json['messages']}
    call.gid, call.send, call.read = gid, send, read
    return call


def test_group_reply_quotes_and_tells_the_person(api, group, monkeypatch):
    pushes = []
    monkeypatch.setattr(groups_controller, '_push_if_offline', lambda *a: pushes.append(a))
    first = group.send('Who drives?', 'bob').json['message']
    answer = group.send('I can', 'alice', first['id'])
    assert answer.status_code == 201
    quote = group.read('carol')[answer.json['message']['id']]['reply_to']
    assert quote == {'id': first['id'], 'sender': 'bob', 'content': 'Who drives?', 'sender_display': '乙'}
    (to, sender, payload), = pushes
    assert (to, sender) == ('bob', 'alice')
    assert payload['title'] == 'Hikers' and payload['body'] == '甲 replied to you: I can'

    def replied(user):
        return api('GET', '/api/groups', user=user).json['groups'][0]['replied_to_me']
    assert replied('bob') is True and replied('carol') is False and replied('alice') is False
    group('POST', '/read', 'bob')
    assert replied('bob') is False


def test_group_reply_push_speaks_the_readers_language_and_skips_yourself(api, group, monkeypatch):
    pushes = []
    monkeypatch.setattr(groups_controller, '_push_if_offline', lambda *a: pushes.append(a))
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='bob').update({'lang': 'zh'})
        s.commit()
    first = group.send('谁开车', 'bob').json['message']
    group.send('我', 'alice', first['id'])
    group.send('改口了', 'bob', first['id'])
    assert [p[2]['body'] for p in pushes] == ['甲回复了你：我']


@pytest.mark.parametrize('reply_to, status', [(7, 400), ('missing', 404), ('other-group', 404)])
def test_group_reply_needs_a_message_of_this_group(api, group, reply_to, status):
    if reply_to == 'other-group':
        other = api('POST', '/api/groups', json={'name': 'Other'}).json['group']['id']
        reply_to = api('POST', f'/api/groups/{other}/messages', json={'content': 'x'}).json['message']['id']
    assert group.send('Hi', 'alice', reply_to).status_code == status


def test_group_reactions(api, group, pushed):
    message = group.send('Trail is open').json['message']

    def react(emoji, user):
        return group('PUT', f"/messages/{message['id']}/reaction", user, json={'emoji': emoji}).status_code
    assert react('like', 'bob') == 200 and react('heart', 'bob') == 200 and react('like', 'carol') == 200
    assert {(r['username'], r['emoji']) for r in group.read()[message['id']]['reactions']} == {
        ('bob', 'heart'), ('carol', 'like')}
    assert ('group_message', 'user_alice', {'group_id': group.gid}) in pushed
    assert react('fire', 'bob') == 400
    assert react('🎉', 'bob') == 200
    assert {'username': 'bob', 'emoji': '🎉'} in group.read()[message['id']]['reactions']
    assert group('PUT', f"/messages/{message['id']}/reaction", 'bob', json=[1]).status_code == 400
    assert len(group.read()[message['id']]['reactions']) == 2
    assert react('like', 'boss') == 403    # not a member
    assert react(None, 'bob') == 200
    group('DELETE', f"/messages/{message['id']}")
    assert react('like', 'bob') == 404
    assert group.read()[message['id']]['reactions'] == []


def test_group_quotes_and_reactions_hide_people_you_blocked(api, group):
    rude = group.send('Rude', 'bob').json['message']
    quoting = group.send('Really?', 'carol', rude['id']).json['message']
    group('PUT', f"/messages/{quoting['id']}/reaction", 'bob', json={'emoji': 'like'})
    mine = group.send('Nice day').json['message']
    assert mine['reply_to'] is None and mine['reactions'] == []
    api('POST', '/api/moderation/blocks/bob')
    for mid, user in ((mine['id'], 'bob'), (rude['id'], 'alice')):
        assert group('PUT', f'/messages/{mid}/reaction', user, json={'emoji': 'like'}).status_code == 404
    seen = group.read()
    assert rude['id'] not in seen
    assert seen[quoting['id']]['reply_to'] == {'id': rude['id'], 'sender': None, 'content': None, 'sender_display': ''}
    assert seen[quoting['id']]['reactions'] == []
    # Carol blocked nobody and still sees all of it.
    assert group.read('carol')[quoting['id']]['reply_to']['content'] == 'Rude'


def test_group_recall_removes_the_quote_and_reactions_go_with_the_group(api, group):
    first = group.send('Meet at 8').json['message']
    answer = group.send('OK', 'bob', first['id']).json['message']
    group('PUT', f"/messages/{answer['id']}/reaction", json={'emoji': 'like'})
    group('DELETE', f"/messages/{first['id']}")
    assert group.read()[answer['id']]['reply_to']['content'] is None
    market_db.delete_group(group.gid)
    with market_db.Session() as s:
        assert s.query(market_db.MessageReaction).count() == 0


# ── the tables that are live today ────────────────────────────────────────────

def test_old_messages_survive_the_new_columns(monkeypatch, tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path}/legacy.db')
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine)
    with engine.begin() as c:
        c.execute(text('DROP TABLE private_chat_messages'))
        c.execute(text('DROP TABLE message_reactions'))
        c.execute(text('CREATE TABLE private_chat_messages (id VARCHAR(36) PRIMARY KEY, room_key VARCHAR(201) NOT NULL, '
                       'sender VARCHAR(100) NOT NULL, content TEXT NOT NULL, created_at DATETIME NOT NULL)'))
        c.execute(text("INSERT INTO private_chat_messages VALUES ('old', 'alice:bob', 'bob', 'Hi', '2026-01-01 00:00:00.000000')"))
    for _ in range(2):   # every start runs it
        market_db.Base.metadata.create_all(engine)
        market_db._migrate_columns()
    old, = market_db.get_chat_history('alice', 'bob')['messages']
    assert (old['content'], old['reply_to'], old['reactions'], old['deleted_at']) == ('Hi', None, [], None)
    engine.dispose()


# ── clearing a private chat ───────────────────────────────────────────────────

def chats(api, user='alice'):
    return [c['username'] for c in api('GET', '/api/friends/conversations', user=user).json['conversations']]


def test_clearing_a_chat_empties_my_side_only(api):
    old = say('bob', 'Before')
    assert api('DELETE', '/api/friends/bob/history').json == {'ok': True}
    assert history(api) == {} and chats(api) == [] and market_db.get_unread_counts('alice') == {}
    assert list(history(api, 'bob', 'alice')) == [old['id']] and chats(api, 'bob') == ['alice']
    with market_db.Session() as s:   # kept for a report
        assert s.get(market_db.PrivateChatMessage, old['id']).content == 'Before'
    new = say('bob', 'After')
    assert list(history(api)) == [new['id']] and chats(api) == ['bob']
    assert market_db.get_unread_counts('alice') == {'bob': 1}
    assert api('GET', f"/api/friends/bob/history?before={new['id']}").json['messages'] == []


def test_clearing_all_chats_takes_every_room_of_mine_and_no_other(api):
    say('bob', 'One')
    market_db.save_chat_message('alice:carol', 'alice', 'Two')
    market_db.save_chat_message('bob:carol', 'bob', 'Theirs')
    assert api('DELETE', '/api/friends/conversations').json == {'ok': True}
    assert chats(api) == [] and market_db.get_unread_counts('alice') == {}
    assert sorted(chats(api, 'bob')) == ['alice', 'carol']
    assert api('DELETE', '/api/friends/conversations').json == {'ok': True}   # nothing left is fine


def test_a_name_with_an_underscore_has_only_its_own_rooms(api):
    market_db.save_chat_message('alice:bob', 'alice', 'Not yours')
    market_db.save_chat_message('a_b:carol', 'carol', 'Yours')
    market_db.save_chat_message('axb:carol', 'carol', 'Not yours either')
    assert market_db.get_unread_counts('a_b') == {'carol': 1}


def test_clearing_needs_a_login(api):
    for path in ('/api/friends/bob/history', '/api/friends/conversations'):
        assert api('DELETE', path, user=None).status_code == 401
