"""Gender + birthday on the Account tab, and the zodiac badge derived from it.

Run: python -m unittest discover -s tests -p test_zodiac_profile.py -v

In-memory DB only. The real route functions are loaded from the source by
AST, like test_profile_settings, so the application bootstrap (which writes
default users to the on-disk database on import) never runs.
"""
import ast
from datetime import date, timedelta
from functools import wraps
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db, moderation_db
from Backend.Service.zodiac import zodiac_for


class ZodiacTableTest(unittest.TestCase):
    def test_boundaries_and_wraparound(self):
        cases = {
            '2000-03-21': 'Aries', '2000-04-19': 'Aries', '2000-04-20': 'Taurus',
            '2000-05-21': 'Gemini', '2000-06-21': 'Cancer', '2000-07-23': 'Leo',
            '2000-08-23': 'Virgo', '2000-09-23': 'Libra', '2000-10-23': 'Scorpio',
            '2000-11-22': 'Sagittarius', '2000-12-22': 'Capricorn',
            '2000-12-31': 'Capricorn', '2000-01-01': 'Capricorn', '2000-01-19': 'Capricorn',
            '2000-01-20': 'Aquarius', '2000-02-18': 'Aquarius', '2000-02-19': 'Pisces',
            '2000-03-20': 'Pisces',
        }
        for iso, name in cases.items():
            with self.subTest(iso):
                self.assertEqual(zodiac_for(iso)['name'], name)
                self.assertEqual(zodiac_for(date.fromisoformat(iso))['name'], name)
        self.assertEqual(zodiac_for('1995-08-01'), {'key': 'leo', 'name': 'Leo', 'name_zh': '狮子座', 'symbol': '♌'})

    def test_no_birthday_no_sign(self):
        for empty in (None, '', 'not-a-date'):
            self.assertIsNone(zodiac_for(empty))


class AccountFieldsTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        moderation_db.Base.metadata.create_all(self.engine)
        moderation_patcher = patch.multiple(moderation_db, engine=self.engine, Session=self.sessions)
        moderation_patcher.start()
        self.addCleanup(moderation_patcher.stop)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)
        for name in ('owner', 'stranger'):
            db.db_create_user(name, 'secret-password', 'user', email='secret@example.test', display_name=name.title())
        # The real UserManager, imported only after Session points at the
        # in-memory DB so its default-user bootstrap lands there too.
        from Backend.Controller.user_manager import UserManager
        manager = UserManager()
        scope = dict(__name__='Backend.Controller.zodiac_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     user_manager=manager, market_db=db,
                     auth_bp=Blueprint('test_auth', __name__, url_prefix='/api/auth'))
        root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
        tree = ast.parse((root / 'auth_controller.py').read_text())
        for name in ('login_required', 'login_optional', 'update_own_profile', 'get_user_public'):
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'auth_controller.py', 'exec'), scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['auth_bp'])
        self.client = app.test_client()
        self.manager = manager
        # Unrelated public XP/pet cards are not under test.
        stubs = {
            'xp_db': SimpleNamespace(public_summary=lambda *args: {}),
            'pet_db': SimpleNamespace(public_card=lambda *args: None),
            'pet_controller': SimpleNamespace(PET_CLOSED_BETA=True),
        }
        self.modules = patch.dict(sys.modules, {f'Backend.Controller.{k}': v for k, v in stubs.items()})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        # Same reason as test_profile_settings: `from Backend.Controller import
        # xp_db` resolves through the package attribute when the real module
        # was imported earlier in the run, so the attribute is stubbed too.
        import Backend.Controller as controller_pkg
        for name, stub in stubs.items():
            attr = patch.object(controller_pkg, name, stub, create=True)
            attr.start()
            self.addCleanup(attr.stop)

    def as_user(self, username):
        with self.client.session_transaction() as s:
            s.clear()
            if username:
                s['session_token'] = username

    def save(self, data):
        self.as_user('owner')
        with patch.object(self.manager, 'validate_session', lambda token: db.db_get_user(token)):
            return self.client.put('/api/auth/profile', json=data)

    def public(self, viewer):
        self.as_user(viewer)
        with patch.object(self.manager, 'validate_session', lambda token: db.db_get_user(token)):
            response = self.client.get('/api/auth/users/owner/public')
        self.assertEqual(response.status_code, 200)
        return response.get_json()['user']

    def test_save_roundtrip_and_self_view(self):
        response = self.save({'gender': 'nonbinary', 'birthday': '1995-08-01'})
        self.assertEqual(response.status_code, 200, response.get_json())
        body = response.get_json()
        self.assertEqual(body['gender'], 'nonbinary')
        self.assertEqual(body['birthday'], '1995-08-01')
        self.assertEqual(body['zodiac']['name'], 'Leo')
        stored = db.db_get_user('owner')
        self.assertEqual(stored['gender'], 'nonbinary')
        self.assertEqual(stored['birthday'], '1995-08-01')
        # What login / check-session hand the owner.
        me = self.manager._self_user_dict(stored)
        self.assertEqual(me['gender'], 'nonbinary')
        self.assertEqual(me['birthday'], '1995-08-01')
        self.assertEqual(me['zodiac']['symbol'], '♌')
        # Clearing: '' drops the date and the sign with it; gender back to unset.
        response = self.save({'gender': '', 'birthday': ''})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.get_json()['zodiac'])
        stored = db.db_get_user('owner')
        self.assertEqual((stored['gender'], stored['birthday']), ('', ''))
        self.assertIsNone(self.manager._self_user_dict(stored)['zodiac'])

    def test_other_fields_leave_them_alone(self):
        self.save({'gender': 'female', 'birthday': '1990-02-19'})
        self.assertEqual(self.save({'display_name': 'New Name'}).status_code, 200)
        stored = db.db_get_user('owner')
        self.assertEqual((stored['display_name'], stored['gender'], stored['birthday']), ('New Name', 'female', '1990-02-19'))

    def test_rejections_are_atomic(self):
        self.save({'gender': 'male', 'birthday': '1990-02-19'})
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        for payload, message in [
            ({'birthday': tomorrow}, 'future'),
            ({'birthday': '2099-01-01'}, 'future'),
            ({'birthday': '1899-12-31'}, '1900'),
            ({'birthday': 'yesterday'}, 'YYYY-MM-DD'),
            ({'birthday': '1990-13-01'}, 'YYYY-MM-DD'),
            ({'birthday': 19900219}, 'YYYY-MM-DD'),
            ({'gender': 'other'}, 'gender'),
            ({'gender': 7}, 'gender'),
            ({'gender': 'female', 'birthday': tomorrow}, 'future'),
        ]:
            with self.subTest(payload=payload):
                response = self.save(payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn(message, response.get_json()['error'])
        stored = db.db_get_user('owner')
        self.assertEqual((stored['gender'], stored['birthday']), ('male', '1990-02-19'))
        # Today itself is allowed: a birthday is not in the future on the day.
        self.assertEqual(self.save({'birthday': date.today().isoformat()}).status_code, 200)

    def test_public_profile_shows_sign_only(self):
        self.save({'gender': 'female', 'birthday': '1990-02-19'})
        for viewer in (None, 'stranger', 'owner'):
            with self.subTest(viewer=viewer):
                user = self.public(viewer)
                self.assertEqual(user['zodiac'], {'key': 'pisces', 'name': 'Pisces', 'name_zh': '双鱼座', 'symbol': '♓'})
                for secret in ('birthday', 'gender', 'email', 'password'):
                    self.assertNotIn(secret, user)

    def test_public_profile_without_birthday_has_no_sign(self):
        self.save({'gender': 'male'})
        for viewer in (None, 'stranger', 'owner'):
            with self.subTest(viewer=viewer):
                user = self.public(viewer)
                self.assertNotIn('zodiac', user)
                self.assertNotIn('gender', user)

    def test_migration_twice_keeps_rows(self):
        with self.engine.begin() as connection:
            connection.execute(text('ALTER TABLE user DROP COLUMN gender'))
            connection.execute(text('ALTER TABLE user DROP COLUMN birthday'))
        db._migrate_columns()
        db._migrate_columns()
        user = db.db_get_user('owner')
        self.assertEqual((user['gender'], user['birthday']), ('', ''))
        self.assertEqual(self.save({'birthday': '1988-11-22'}).status_code, 200)
        self.assertEqual(self.public('stranger')['zodiac']['name'], 'Sagittarius')


if __name__ == '__main__':
    unittest.main()
