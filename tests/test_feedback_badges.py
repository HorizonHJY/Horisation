"""Public message-board badges, including replies and immediate post responses.

AST route harness and in-memory tables avoid the application/user bootstrap.
"""
from datetime import datetime, timedelta
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db, mbti_db, moderation_db
from Backend.Service.visibility import exclude_for
from Backend.Service.content_filter import check as content_blocked
from Backend.Service.zodiac import zodiac_for
from tests.test_meetup_lifecycle import _lift


class FeedbackBadgeTest(unittest.TestCase):
    def setUp(self):
        engine = create_engine('sqlite:///:memory:')
        self.addCleanup(engine.dispose)
        sessions = sessionmaker(bind=engine)
        for module in (market_db, mbti_db, moderation_db):
            module.Base.metadata.create_all(engine)
            patcher = patch.object(module, 'Session', sessions)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sessions = sessions
        self.users = {
            'author': {'username': 'author', 'display_name': 'Author', 'avatar_url': '/avatar.png',
                       'birthday': '1995-08-01', 'gender': 'nonbinary', 'zodiac_visible': True},
            'reader': {'username': 'reader', 'display_name': 'Reader'},
        }
        manager = SimpleNamespace(_load_users=lambda: self.users,
                                  validate_session=lambda token: self.users.get(token))
        scope = dict(__name__='Backend.Controller.feedback_badge_test_routes',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     market_db=market_db, mbti_db=mbti_db, zodiac_for=zodiac_for,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                     user_manager=manager, COLOR_MIN_LEVEL=2,
                     xp_db=SimpleNamespace(get_xp=lambda user: 0, level_for=lambda xp: {'level': 1}),
                     feedback_bp=Blueprint('feedback_test', __name__, url_prefix='/api/feedback'))
        _lift('auth_controller.py', ['login_required', 'login_optional'], scope)
        _lift('feedback_controller.py', ['_build_author_map', '_enrich', 'get_messages',
                                        'get_replies', 'post_message'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['feedback_bp'])
        self.client = app.test_client()
        self.post = market_db.post_message('author', 'Author', 'Hello')

    def as_user(self, username):
        with self.client.session_transaction() as state:
            state.clear()
            if username:
                state['session_token'] = username

    def messages(self):
        response = self.client.get('/api/feedback/messages')
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assert_private_fields_absent(body)
        return body['messages']

    def assert_private_fields_absent(self, value):
        if isinstance(value, dict):
            self.assertFalse({'birthday', 'gender'} & value.keys())
            for child in value.values():
                self.assert_private_fields_absent(child)
        elif isinstance(value, list):
            for child in value:
                self.assert_private_fields_absent(child)

    def test_public_badges_on_list_replies_and_post_response(self):
        mbti_db.record('author', 'INTJ', {}, 'short', visibility='public')
        first = market_db.post_message('author', 'Author', 'Reply', self.post['id'])
        market_db.post_message('author', 'Author', 'Nested reply', first['id'])
        message = self.messages()[0]
        replies = self.client.get(f"/api/feedback/messages/{self.post['id']}/replies").get_json()['replies']
        self.as_user('author')
        response = self.client.post('/api/feedback/messages', json={'content': 'New post'})
        self.assertEqual(response.status_code, 201)
        all_rows = [message, *message['top_replies'], *replies, replies[1]['reply_to'], response.get_json()['message']]
        for row in all_rows:
            self.assertEqual(row['mbti_type'], 'INTJ')
            self.assertEqual(row['mbti_label'], 'INTJ')
            self.assertEqual(row['zodiac'], zodiac_for('1995-08-01'))
            self.assertEqual(row['avatar_url'], '/avatar.png')
            self.assert_private_fields_absent(row)

    def test_page_holds_six_top_level_messages_and_says_so(self):
        """Six a page, an even number: the desktop board is two columns.
        The page reads `per_page` from the response to count its pages."""
        for i in range(8):
            market_db.post_message('author', 'Author', f'Post {i}')
        first = self.client.get('/api/feedback/messages').get_json()
        second = self.client.get('/api/feedback/messages?page=2').get_json()
        self.assertEqual(market_db.BOARD_PAGE_SIZE, 6)
        self.assertEqual(first['per_page'], 6)
        self.assertEqual(len(first['messages']), 6)
        self.assertEqual(first['total'], 9)          # 8 here + the one from setUp
        self.assertEqual(len(second['messages']), 3)
        self.assertFalse({m['id'] for m in first['messages']} & {m['id'] for m in second['messages']})

    def test_private_and_friends_mbti_never_leak_even_to_author(self):
        for visibility in ('friends', 'private'):
            mbti_db.wipe('author')
            mbti_db.record('author', 'INFJ', {}, 'short', visibility=visibility)
            for viewer in (None, 'reader', 'author'):
                with self.subTest(visibility=visibility, viewer=viewer):
                    self.as_user(viewer)
                    self.assertIsNone(self.messages()[0]['mbti_type'])

    def test_latest_private_result_does_not_reveal_older_public_result(self):
        old = mbti_db.record('author', 'INTJ', {}, 'short', visibility='public')
        with self.sessions() as db:
            db.query(mbti_db.MBTIResult).filter_by(id=old['id']).update({'taken_at': datetime.now() - timedelta(days=1)})
            db.commit()
        mbti_db.record('author', 'INFJ', {}, 'short', visibility='private')
        self.assertIsNone(self.messages()[0]['mbti_type'])

    def test_hidden_or_missing_birthday_means_no_zodiac(self):
        for visible, birthday in ((False, '1995-08-01'), (True, ''), (True, None)):
            with self.subTest(visible=visible, birthday=birthday):
                self.users['author'].update(zodiac_visible=visible, birthday=birthday)
                self.assertIsNone(self.messages()[0]['zodiac'])


if __name__ == '__main__':
    unittest.main()
