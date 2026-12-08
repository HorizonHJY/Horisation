"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_housing.py -v

Housing upgrade: the sublets table now supports two listing types.

- `sublet`: tenant transfer with a fixed start_date and end_date;
- `landlord`: direct rental that may be open-ended (end_date NULL) and
  may carry an optional lease length in months.

Legacy rows must continue to read as 'sublet'. The public list keeps
hiding sublet rows whose end_date has passed, but landlord rows with no
end_date always stay visible while status == 'open'. The startup
migration rebuilds the old NOT NULL end_date column in place without
losing rows or images and is idempotent on re-run.
"""
import os
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db


class HousingModelTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)
        db.db_create_user('landlord_alice', 'secret-password', 'user',
                          email='a@example.test', display_name='Alice')
        db.db_create_user('tenant_bob', 'secret-password', 'user',
                          email='b@example.test', display_name='Bob')

    # ── create / validate ─────────────────────────────────────────

    def test_create_sublet_requires_end_date(self):
        with self.assertRaises(ValueError) as cm:
            db.create_sublet(owner='tenant_bob', apartment='Icon', rent=1500,
                             start_date=date(2027, 1, 1), end_date=None,
                             listing_type='sublet')
        self.assertEqual(cm.exception.args[0], 'END_DATE_REQUIRED')

    def test_create_sublet_rejects_end_before_start(self):
        with self.assertRaises(ValueError) as cm:
            db.create_sublet(owner='tenant_bob', apartment='Icon', rent=1500,
                             start_date=date(2027, 2, 1), end_date=date(2027, 1, 1),
                             listing_type='sublet')
        self.assertEqual(cm.exception.args[0], 'END_BEFORE_START')

    def test_create_landlord_allows_null_end_date(self):
        sid = db.create_sublet(owner='landlord_alice', apartment='Loop Tower',
                               rent=2000, start_date=date(2027, 1, 1), end_date=None,
                               listing_type='landlord', lease_months=12)
        row = db.get_sublet(sid)
        self.assertEqual(row['listing_type'], 'landlord')
        self.assertIsNone(row['end_date'])
        self.assertEqual(row['lease_months'], 12)

    def test_create_rejects_unknown_type(self):
        with self.assertRaises(ValueError) as cm:
            db.create_sublet(owner='landlord_alice', apartment='X', rent=100,
                             start_date=date(2027, 1, 1), end_date=date(2027, 2, 1),
                             listing_type='commune')
        self.assertEqual(cm.exception.args[0], 'BAD_LISTING_TYPE')

    def test_create_landlord_rejects_bad_lease_months(self):
        with self.assertRaises(ValueError) as cm:
            db.create_sublet(owner='landlord_alice', apartment='X', rent=100,
                             start_date=date(2027, 1, 1), end_date=None,
                             listing_type='landlord', lease_months=120)
        self.assertEqual(cm.exception.args[0], 'BAD_LEASE_MONTHS')

    def test_sublet_clears_lease_months_even_if_sent(self):
        # Sending lease_months with a sublet is silently dropped; the field
        # only makes sense for landlord rentals.
        sid = db.create_sublet(owner='tenant_bob', apartment='X', rent=100,
                               start_date=date(2027, 1, 1), end_date=date(2027, 6, 1),
                               listing_type='sublet', lease_months=6)
        self.assertIsNone(db.get_sublet(sid)['lease_months'])

    # ── update / validate ─────────────────────────────────────────

    def test_update_landlord_to_sublet_requires_end_date(self):
        sid = db.create_sublet(owner='landlord_alice', apartment='L', rent=1000,
                               start_date=date(2027, 1, 1), end_date=None,
                               listing_type='landlord')
        with self.assertRaises(ValueError):
            db.update_sublet(sid, 'landlord_alice', listing_type='sublet', end_date=None)

    def test_update_bad_listing_type_rejected(self):
        sid = db.create_sublet(owner='tenant_bob', apartment='X', rent=100,
                               start_date=date(2027, 1, 1), end_date=date(2027, 2, 1),
                               listing_type='sublet')
        with self.assertRaises(ValueError):
            db.update_sublet(sid, 'tenant_bob', listing_type='bogus')

    # ── listing visibility ────────────────────────────────────────

    def test_public_list_hides_expired_sublet_shows_open_landlord(self):
        yesterday = date.today() - timedelta(days=1)
        future    = date.today() + timedelta(days=30)
        expired = db.create_sublet(owner='tenant_bob', apartment='Expired', rent=1,
                                   start_date=yesterday - timedelta(days=60),
                                   end_date=yesterday, listing_type='sublet')
        live_sub = db.create_sublet(owner='tenant_bob', apartment='Live Sub', rent=2,
                                    start_date=date.today(), end_date=future,
                                    listing_type='sublet')
        open_landlord = db.create_sublet(owner='landlord_alice', apartment='Open Lease',
                                         rent=3, start_date=date.today(),
                                         end_date=None, listing_type='landlord')
        ids = {r['id'] for r in db.list_sublets()}
        self.assertIn(live_sub, ids)
        self.assertIn(open_landlord, ids)
        self.assertNotIn(expired, ids)

    def test_dict_includes_listing_type_and_lease_months(self):
        sid = db.create_sublet(owner='landlord_alice', apartment='X', rent=1,
                               start_date=date(2027, 1, 1), end_date=None,
                               listing_type='landlord', lease_months=9)
        row = db.get_sublet(sid)
        self.assertEqual(row['listing_type'], 'landlord')
        self.assertEqual(row['lease_months'], 9)
        self.assertIsNone(row['end_date'])


class HousingMigrationTest(unittest.TestCase):
    """Rebuild path for a pre-existing sublets table: end_date NOT NULL and
    no listing_type / lease_months columns. The migration must copy every
    row, keep image joins intact, and be a no-op on re-run."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        self.tmp.close()
        self.path = self.tmp.name
        self.addCleanup(lambda: os.unlink(self.path) if os.path.exists(self.path) else None)

        # Hand-craft a pre-housing sublets table so the rebuild branch runs.
        con = sqlite3.connect(self.path)
        cur = con.cursor()
        cur.execute("""
            CREATE TABLE sublets (
                id VARCHAR(36) NOT NULL PRIMARY KEY,
                owner_username VARCHAR(100) NOT NULL,
                apartment VARCHAR(100) NOT NULL,
                rent FLOAT NOT NULL,
                start_date DATE NOT NULL,
                end_date DATE NOT NULL,
                layout VARCHAR(20) NOT NULL DEFAULT 'other',
                area VARCHAR(100) NOT NULL DEFAULT '',
                furnished VARCHAR(20) NOT NULL DEFAULT 'no',
                description TEXT NOT NULL DEFAULT '',
                contact VARCHAR(200) NOT NULL DEFAULT '',
                status VARCHAR(20) NOT NULL DEFAULT 'open',
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL
            )
        """)
        cur.execute("CREATE INDEX ix_sublets_owner_username ON sublets (owner_username)")
        cur.execute("""
            CREATE TABLE sublet_images (
                id VARCHAR(36) NOT NULL PRIMARY KEY,
                sublet_id VARCHAR(36) NOT NULL REFERENCES sublets(id),
                r2_url VARCHAR(500) NOT NULL,
                r2_key VARCHAR(500) NOT NULL,
                display_order INTEGER NOT NULL DEFAULT 0
            )
        """)
        cur.execute("INSERT INTO sublets VALUES ('s1','bob','Icon',1500,'2026-01-01','2026-06-01','1b1b','','no','','','open','2026-01-01 00:00:00','2026-01-01 00:00:00')")
        cur.execute("INSERT INTO sublets VALUES ('s2','bob','Loop',1800,'2026-02-01','2026-07-01','2b2b','','no','','','open','2026-02-01 00:00:00','2026-02-01 00:00:00')")
        cur.execute("INSERT INTO sublet_images VALUES ('i1','s1','http://ex/a.jpg','k1',0)")
        cur.execute("INSERT INTO sublet_images VALUES ('i2','s1','http://ex/b.jpg','k2',1)")
        con.commit(); con.close()

        self.engine = create_engine(f'sqlite:///{self.path}')
        self.engine_patch = patch.object(db, 'engine', self.engine)
        self.engine_patch.start()
        self.addCleanup(self.engine_patch.stop)
        self.addCleanup(self.engine.dispose)
        self.sessions = sessionmaker(bind=self.engine)
        self.session_patch = patch.object(db, 'Session', self.sessions)
        self.session_patch.start()
        self.addCleanup(self.session_patch.stop)

    def _column_is_nullable(self, column):
        with self.engine.connect() as c:
            info = c.execute(text("PRAGMA table_info(sublets)")).all()
        row = [r for r in info if r[1] == column][0]
        # pragma_table_info row: cid, name, type, notnull, dflt_value, pk
        return row[3] == 0

    def test_migration_rebuilds_schema_and_preserves_rows(self):
        self.assertFalse(self._column_is_nullable('end_date'))
        db._migrate_sublets_housing()
        # Schema targets reached.
        self.assertTrue(self._column_is_nullable('end_date'))
        with self.engine.connect() as c:
            info = {r[1] for r in c.execute(text("PRAGMA table_info(sublets)")).all()}
        self.assertIn('listing_type', info)
        self.assertIn('lease_months', info)
        # Rows survived and legacy rows read as 'sublet'.
        with self.engine.connect() as c:
            rows = c.execute(text("SELECT id, listing_type, end_date FROM sublets ORDER BY id")).all()
            imgs = c.execute(text("SELECT id, sublet_id FROM sublet_images ORDER BY id")).all()
        self.assertEqual([r[0] for r in rows], ['s1', 's2'])
        self.assertEqual([r[1] for r in rows], ['sublet', 'sublet'])
        self.assertEqual([r[2] for r in rows], ['2026-06-01', '2026-07-01'])
        self.assertEqual(imgs, [('i1', 's1'), ('i2', 's1')])

    def test_migration_is_idempotent(self):
        db._migrate_sublets_housing()
        # Second call must not throw and row count must stay the same.
        db._migrate_sublets_housing()
        with self.engine.connect() as c:
            n = c.execute(text("SELECT COUNT(*) FROM sublets")).scalar()
            m = c.execute(text("SELECT COUNT(*) FROM sublet_images")).scalar()
        self.assertEqual(n, 2)
        self.assertEqual(m, 2)


if __name__ == '__main__':
    unittest.main()
