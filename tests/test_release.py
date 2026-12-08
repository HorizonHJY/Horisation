"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_release.py -v

Covers the version-history store and its public API:

- init_release_db creates app_releases and seeds the fixture rows,
  idempotent: a second init adds nothing and does not duplicate;
- record_release inserts when the version is new, updates in place when
  the same version is re-recorded with changed fields, and reports
  "unchanged" when nothing moved;
- /api/version returns the newest release; /api/version/history returns
  rows newest first and respects limit.
"""
import importlib
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


def _fresh_db():
    """Rebuild release_db against a tmp SQLite file so seed/history work
    as they do in production (shared file, real indexes, WAL hook).
    Returns (module, tmp_path)."""
    import Backend.Controller.release_db as mod
    # Reload the module so module-level constants point at a fresh file.
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    tmp.close()
    mod.DB_PATH = tmp.name
    mod.engine = create_engine(f'sqlite:///{tmp.name}', echo=False,
                               connect_args={'check_same_thread': False})
    event.listen(mod.engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
    mod.Session = sessionmaker(bind=mod.engine)
    mod.Base.metadata.create_all(mod.engine)
    return mod, tmp.name


class ReleaseDbTest(unittest.TestCase):
    def setUp(self):
        self.mod, self.tmp = _fresh_db()

    def tearDown(self):
        try:
            os.unlink(self.tmp)
        except OSError:
            pass

    def test_seed_is_idempotent(self):
        self.mod._seed_backfill()
        first = self.mod.get_history(limit=200)
        self.assertGreaterEqual(len(first), 9)
        versions = [r['version'] for r in first]
        # 1.0.01 .. 1.0.09 all present
        for v in ('1.0.01', '1.0.02', '1.0.03', '1.0.04', '1.0.05',
                  '1.0.06', '1.0.07', '1.0.08', '1.0.09'):
            self.assertIn(v, versions, f'missing seeded version {v}')

        # Second seed must not duplicate or change existing rows.
        self.mod._seed_backfill()
        second = self.mod.get_history(limit=200)
        self.assertEqual(len(first), len(second))
        self.assertEqual(
            sorted([r['version'] for r in first]),
            sorted([r['version'] for r in second]),
        )

    def test_record_release_inserts_then_leaves_unchanged(self):
        out = self.mod.record_release(
            version='1.0.10', git_sha='9ce1b8d',
            summary_zh='中文', summary_en='English',
            released_at=datetime(2026, 12, 8, 22, 15, 26),
            deploy_run_id='run-42', created_by='deploy',
        )
        self.assertEqual(out['action'], 'inserted')

        # Same inputs: unchanged.
        again = self.mod.record_release(
            version='1.0.10', git_sha='9ce1b8d',
            summary_zh='中文', summary_en='English',
            released_at=datetime(2026, 12, 8, 22, 15, 26),
            deploy_run_id='run-42', created_by='deploy',
        )
        self.assertEqual(again['action'], 'unchanged')

        # Only one row for that version.
        all_rows = self.mod.get_history(limit=200)
        matching = [r for r in all_rows if r['version'] == '1.0.10']
        self.assertEqual(len(matching), 1)

    def test_record_release_updates_sha_and_summary_in_place(self):
        self.mod.record_release(
            version='1.0.10', git_sha='aaaaaaa',
            summary_zh='old', summary_en='old',
        )
        updated = self.mod.record_release(
            version='1.0.10', git_sha='bbbbbbb',
            summary_zh='new', summary_en='new',
        )
        self.assertEqual(updated['action'], 'updated')
        self.assertEqual(updated['git_sha'], 'bbbbbbb')
        self.assertEqual(updated['summary_en'], 'new')
        # Still one row.
        matching = [r for r in self.mod.get_history(200) if r['version'] == '1.0.10']
        self.assertEqual(len(matching), 1)

    def test_get_current_is_newest_by_released_at(self):
        self.mod.record_release(version='1.0.01', git_sha='a',
                                summary_zh='a', summary_en='a',
                                released_at=datetime(2026, 1, 1))
        self.mod.record_release(version='1.0.10', git_sha='b',
                                summary_zh='b', summary_en='b',
                                released_at=datetime(2026, 12, 8))
        self.mod.record_release(version='1.0.05', git_sha='c',
                                summary_zh='c', summary_en='c',
                                released_at=datetime(2026, 6, 1))
        cur = self.mod.get_current()
        self.assertEqual(cur['version'], '1.0.10')

    def test_history_respects_limit_and_newest_first(self):
        for i, day in enumerate([3, 1, 5, 2, 4]):
            self.mod.record_release(
                version=f'1.0.0{i+1}',
                git_sha=f'sha{i}',
                summary_zh='', summary_en='',
                released_at=datetime(2026, 1, day),
            )
        rows = self.mod.get_history(limit=3)
        self.assertEqual(len(rows), 3)
        # Newest first.
        dates = [r['released_at'] for r in rows]
        self.assertEqual(dates, sorted(dates, reverse=True))


class ReleaseApiTest(unittest.TestCase):
    def setUp(self):
        self.mod, self.tmp = _fresh_db()
        # Import the controller after the module has its fresh engine.
        from flask import Flask
        import Backend.Controller.release_controller as rc
        importlib.reload(rc)
        app = Flask(__name__)
        app.register_blueprint(rc.release_bp)
        self.client = app.test_client()

    def tearDown(self):
        try:
            os.unlink(self.tmp)
        except OSError:
            pass

    def test_current_endpoint_returns_newest(self):
        self.mod.record_release(version='1.0.01', git_sha='a',
                                summary_zh='zh1', summary_en='en1',
                                released_at=datetime(2026, 1, 1))
        self.mod.record_release(version='1.0.10', git_sha='b',
                                summary_zh='zh10', summary_en='en10',
                                released_at=datetime(2026, 12, 8))
        r = self.client.get('/api/version')
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(body['ok'])
        self.assertEqual(body['release']['version'], '1.0.10')
        self.assertEqual(body['release']['summary_en'], 'en10')
        self.assertEqual(body['release']['summary_zh'], 'zh10')
        # No secret fields leaked.
        self.assertNotIn('deploy_run_id', body['release'])
        self.assertNotIn('created_by', body['release'])

    def test_history_endpoint_returns_newest_first(self):
        self.mod._seed_backfill()
        r = self.client.get('/api/version/history?limit=5')
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(body['ok'])
        self.assertLessEqual(len(body['releases']), 5)
        # Sorted desc by released_at.
        dates = [r['released_at'] for r in body['releases']]
        self.assertEqual(dates, sorted(dates, reverse=True))

    def test_current_endpoint_empty_state(self):
        r = self.client.get('/api/version')
        body = r.get_json()
        self.assertTrue(body['ok'])
        self.assertIsNone(body['release'])


if __name__ == '__main__':
    unittest.main()
