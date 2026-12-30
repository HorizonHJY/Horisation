"""scripts/seed_review_account.py on an isolated database."""
import importlib.util
import os
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db
from Backend.Controller.user_manager import user_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('seed_review_account', os.path.join(ROOT, 'scripts', 'seed_review_account.py'))
seeder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seeder)


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    market_db.Base.metadata.create_all(engine)
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    market_db.db_create_user('horizon', user_manager.hash_password('Other12345'), 'horizon')
    yield engine
    engine.dispose()


def _upload(log):
    def upload(path):
        assert os.path.isfile(path), path
        log.append(path)
        return f'listings/{os.path.basename(path)}', f'https://img.example/{os.path.basename(path)}'
    return upload


def _counts(db):
    tables = ['user', 'invite_codes', 'listings', 'listing_images', 'messages', 'friendships',
              'private_chat_messages', 'profile_wall']
    with db.connect() as conn:
        return {t: conn.execute(text(f'SELECT COUNT(*) FROM {t}')).scalar() for t in tables}


def test_seed_makes_everything_once(db):
    uploads = []
    first = seeder.seed(password='Review12345', upload=_upload(uploads))
    assert first['password'] == 'Review12345' and not first['warnings'] and not first['kept']
    assert _counts(db) == {'user': 3, 'invite_codes': 1, 'listings': 2, 'listing_images': 2, 'messages': 2,
                           'friendships': 1, 'private_chat_messages': 6,
                           'profile_wall': 1}
    assert market_db.are_friends('appreview', 'appreview2')
    assert len(uploads) == 2

    before = _counts(db)
    second = seeder.seed(upload=_upload(uploads))
    assert second['created'] == [] and second['password'] is None
    assert _counts(db) == before and len(uploads) == 2


def test_the_accounts_can_sign_in_and_meet_no_dialog(db):
    seeder.seed(password='Review12345', photos=False)
    for name in ('appreview', 'appreview2'):
        ok, user = user_manager.authenticate_user(name, 'Review12345')
        assert ok and user['role'] == 'user'
        assert user['needs_terms'] is False and user['ai_consent'] is True


def test_the_listings_are_what_a_visitor_sees(db):
    seeder.seed(password='Review12345', upload=_upload([]))
    for name in ('appreview', 'appreview2'):
        rows = market_db.get_my_listings(name)
        assert len(rows) == 1 and rows[0]['status'] == 'active' and len(rows[0]['images']) == 1


def test_the_invite_code_works_for_a_year(db):
    seeder.seed(password='Review12345', photos=False)
    assert market_db.validate_invite_code(seeder.INVITE_CODE)
    with db.connect() as conn:
        until = conn.execute(text('SELECT valid_to FROM invite_codes')).scalar()
    assert datetime.fromisoformat(str(until)) > datetime.utcnow() + timedelta(days=360)


def test_a_failed_upload_leaves_the_listing_and_says_so(db):
    def broken(path):
        raise RuntimeError('R2 not configured')
    report = seeder.seed(password='Review12345', upload=broken)
    assert len(report['warnings']) == 2
    assert _counts(db)['listings'] == 2 and _counts(db)['listing_images'] == 0


def test_a_weak_password_is_refused_before_anything_is_made(db):
    with pytest.raises(ValueError):
        seeder.seed(password='short')
    assert _counts(db)['user'] == 1


def test_no_password_given_makes_one_inside_the_rule(db):
    report = seeder.seed(photos=False)
    assert seeder.password_problem(report['password']) is None
    assert user_manager.authenticate_user('appreview2', report['password'])[0]
    for _ in range(50):
        assert seeder.password_problem(seeder.new_password()) is None


def test_an_existing_password_is_kept_unless_asked(db):
    seeder.seed(password='Review12345', photos=False)
    seeder.seed(password='Another12345', photos=False)
    assert user_manager.authenticate_user('appreview', 'Review12345')[0]
    report = seeder.seed(password='Another12345', reset_password=True, photos=False)
    assert report['password'] == 'Another12345'
    assert user_manager.authenticate_user('appreview', 'Another12345')[0]
    assert not user_manager.authenticate_user('appreview', 'Review12345')[0]


def test_deactivate_and_activate(db):
    seeder.seed(password='Review12345', photos=False)
    assert seeder.set_active(False) == ['appreview', 'appreview2']
    assert not user_manager.authenticate_user('appreview', 'Review12345')[0]
    assert user_manager.authenticate_user('horizon', 'Other12345')[0], 'nobody else is touched'
    assert seeder.main(['--activate']) == 0
    assert user_manager.authenticate_user('appreview', 'Review12345')[0]


def test_switching_before_seeding_reports_nothing(db):
    assert seeder.set_active(False) == []
    assert seeder.main(['--deactivate']) == 1


def test_no_password_is_written_in_the_script():
    source = open(os.path.join(ROOT, 'scripts', 'seed_review_account.py'), encoding='utf-8').read()
    assert 'Review12345' not in source and "password='" not in source and 'password="' not in source
