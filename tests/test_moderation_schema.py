"""Schema-only iOS prerequisites, exercised against isolated SQLite files."""

from datetime import datetime

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db, moderation_db
from Backend.Controller.moderation_db import Block, HiddenContent, Report


USER_COLUMNS = ('deleted_at', 'terms_accepted_at', 'ai_consent_at', 'suspended_until')


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/market.db')
    for module in (market_db, moderation_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessionmaker(bind=engine))
    yield engine
    engine.dispose()


def _migrate():
    market_db._migrate_columns()
    moderation_db.init_moderation_db()


def _snapshot(engine):
    with engine.connect() as conn:
        schema = conn.exec_driver_sql(
            'SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name'
        ).fetchall()
        rows = {
            table: conn.exec_driver_sql(f'SELECT * FROM "{table}"').fetchall()
            for table in ('user', 'reports', 'blocks', 'hidden_content')
        }
    return schema, rows


def test_legacy_schema_migration_and_second_run_preserve_data(db):
    with db.begin() as conn:
        conn.exec_driver_sql(
            'CREATE TABLE user (id INTEGER PRIMARY KEY, username VARCHAR(100) NOT NULL, '
            'password VARCHAR(255) NOT NULL, role VARCHAR(50) NOT NULL, email VARCHAR(200), '
            'display_name VARCHAR(100), is_active BOOLEAN, created_at DATETIME)'
        )
        conn.exec_driver_sql(
            "INSERT INTO user (id, username, password, role, email, display_name, is_active) "
            "VALUES (1, 'alice', 'hash', 'user', 'alice@example.com', 'Alice', 1)"
        )
    assert not set(USER_COLUMNS) & {c['name'] for c in inspect(db).get_columns('user')}
    assert not {'reports', 'blocks', 'hidden_content'} & set(inspect(db).get_table_names())

    _migrate()
    columns = {c['name']: c for c in inspect(db).get_columns('user')}
    for name in USER_COLUMNS:
        assert str(columns[name]['type']) == 'DATETIME'
        assert columns[name]['nullable']
    assert {'reports', 'blocks', 'hidden_content'} <= set(inspect(db).get_table_names())
    with db.connect() as conn:
        assert conn.exec_driver_sql(
            'SELECT deleted_at, terms_accepted_at, ai_consent_at, suspended_until FROM user'
        ).one() == (None, None, None, None)
        assert conn.exec_driver_sql(
            'SELECT id, username, password, role, email, display_name, is_active FROM user'
        ).one() == (1, 'alice', 'hash', 'user', 'alice@example.com', 'Alice', 1)

    now = datetime(2026, 12, 18, 12)
    with moderation_db.Session.begin() as session:
        session.add_all([
            Report(id='report-1', reporter='alice', target_type='listing', target_id='1',
                   target_owner='bob', reason='spam'),
            Block(blocker='alice', blocked='bob'),
            HiddenContent(target_type='listing', target_id='1', hidden_by='admin',
                          report_id='report-1'),
        ])
        session.execute(text('UPDATE user SET terms_accepted_at = :now'), {'now': now})
    before = _snapshot(db)
    _migrate()
    assert _snapshot(db) == before


def test_fresh_schema_and_user_datetime_round_trip(db):
    market_db.Base.metadata.create_all(db)
    _migrate()
    now = datetime(2026, 12, 18, 12)
    with market_db.Session.begin() as session:
        session.add(market_db.User(username='alice', password='hash', **{
            name: now for name in USER_COLUMNS
        }))
    with market_db.Session() as session:
        user = session.query(market_db.User).one()
        assert all(getattr(user, name) == now for name in USER_COLUMNS)
    before = _snapshot(db)
    _migrate()
    assert _snapshot(db) == before


def test_moderation_indexes_and_primary_keys(db):
    moderation_db.init_moderation_db()
    inspector = inspect(db)
    indexes = {i['name']: i for i in inspector.get_indexes('reports')}
    assert indexes['uq_report_open']['unique']
    assert indexes['uq_report_open']['column_names'] == ['reporter', 'target_type', 'target_id']
    assert str(indexes['uq_report_open']['dialect_options']['sqlite_where']) == "status = 'open'"
    assert indexes['ix_reports_status_created']['column_names'] == ['status', 'created_at']
    assert inspector.get_indexes('blocks')[0]['name'] == 'ix_blocks_blocked'
    assert inspector.get_indexes('blocks')[0]['column_names'] == ['blocked']
    assert inspector.get_pk_constraint('hidden_content')['constrained_columns'] == [
        'target_type', 'target_id',
    ]


def test_only_open_reports_are_unique_and_defaults_work(db):
    moderation_db.init_moderation_db()
    fields = dict(reporter='alice', target_type='listing', target_id='1',
                  target_owner='bob', reason='spam')
    with moderation_db.Session.begin() as session:
        session.add_all([Report(**fields, status=status) for status in ('resolved', 'dismissed')])
        report = Report(**fields)
        session.add(report)
        session.flush()
        assert report.status == 'open'
        assert len(report.id) == 36
        assert isinstance(report.created_at, datetime)
        assert report.action is None and report.resolved_at is None
    with pytest.raises(IntegrityError), moderation_db.Session.begin() as session:
        session.add(Report(**fields))
    # Resolving frees the key for a new report; neither closed row was deduplicated.
    with moderation_db.Session.begin() as session:
        session.query(Report).filter_by(status='open').update({'status': 'resolved'})
        session.add(Report(**fields))
    with moderation_db.Session() as session:
        assert session.query(Report).count() == 4
    # The DDL default also covers inserts that do not go through the ORM.
    with db.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO reports (id, reporter, target_type, target_id, target_owner, reason, created_at) "
            "VALUES ('raw', 'bob', 'user', 'alice', 'alice', 'other', CURRENT_TIMESTAMP)"
        )
        assert conn.exec_driver_sql("SELECT status FROM reports WHERE id = 'raw'").scalar() == 'open'


def test_blocks_are_directed_unique_and_reversible(db):
    moderation_db.init_moderation_db()
    with moderation_db.Session.begin() as session:
        session.add_all([Block(blocker='alice', blocked='bob'), Block(blocker='bob', blocked='alice')])
    with pytest.raises(IntegrityError), moderation_db.Session.begin() as session:
        session.add(Block(blocker='alice', blocked='bob'))
    with moderation_db.Session.begin() as session:
        session.query(Block).filter_by(blocker='alice', blocked='bob').delete()
        session.add(Block(blocker='alice', blocked='bob'))
    with moderation_db.Session() as session:
        assert session.query(Block).count() == 2


def test_hidden_content_is_unique_per_type_and_id(db):
    moderation_db.init_moderation_db()
    with moderation_db.Session.begin() as session:
        session.add_all([
            HiddenContent(target_type=target_type, target_id='1', hidden_by='admin')
            for target_type in ('listing', 'message')
        ])
    with pytest.raises(IntegrityError), moderation_db.Session.begin() as session:
        session.add(HiddenContent(target_type='listing', target_id='1', hidden_by='horizon'))
