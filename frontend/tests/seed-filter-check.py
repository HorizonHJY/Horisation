"""Seed the local SQLite store for the Market filter browser checks.

Run from the repo root with the same interpreter that runs Flask:
    LOCAL_DEV=1 python3 frontend/tests/seed-filter-check.py

Creates `filterseller` / `filter-pass` with six active listings spread over
the four conditions, both delivery attributes and three categories (one of
them older than the "just listed" window), plus three open Wanted posts in
two categories with conditions any / new / used. No photos: the cover
placeholder is enough for a filter check. Idempotent: wipes the `flt-%`
rows first. The check signs in as `filterbuyer` (role horizon, so the
language switch is available and the zh runs work); that account owns no
listings, so Browse shows every seeded row.
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Backend.Controller import market_db as db   # noqa: E402

db.init_db()
if not db.db_get_user('filterseller'):
    db.db_create_user('filterseller', 'filter-pass', 'user', email='filterseller@example.test', display_name='Filter Seller')
if not db.db_get_user('filterbuyer'):
    db.db_create_user('filterbuyer', 'filter-pass', 'horizon', email='filterbuyer@example.test', display_name='Filter Buyer')
else:
    db.db_update_user('filterbuyer', role='horizon')

now = datetime.now(timezone.utc)
listings = [
    # (id, title, category, condition, pickup, delivery, fee, days_ago)
    ('flt-lamp',   'Desk lamp 台灯',          'furniture',   'new',          True,  False, None, 0),
    ('flt-chair',  'Office chair 办公椅',     'furniture',   'used_1y',      False, True,  5,    1),
    ('flt-kettle', 'Electric kettle 电水壶',  'kitchen',     'new',          True,  True,  None, 2),
    ('flt-pan',    'Frying pan 平底锅',       'kitchen',     'used_6m',      True,  False, None, 3),
    ('flt-phone',  'Old phone 旧手机',        'electronics', 'used_1y_plus', False, True,  None, 20),
    ('flt-coat',   'Winter coat 大衣',        'clothing',    'used_6m',      True,  False, None, 4),
]
wanted = [
    # (id, title, category, condition)
    ('flt-w-desk',   'Looking for a desk 求购书桌',       'furniture', 'any'),
    ('flt-w-blend',  'Blender wanted 求购料理机',          'kitchen',   'new'),
    ('flt-w-jacket', 'Used jacket wanted 求购二手外套',    'clothing',  'used'),
]
with db.Session() as s:
    s.query(db.ListingImage).filter(db.ListingImage.listing_id.like('flt-%')).delete(synchronize_session=False)
    s.query(db.Listing).filter(db.Listing.id.like('flt-%')).delete(synchronize_session=False)
    s.query(db.WantedListing).filter(db.WantedListing.id.like('flt-%')).delete(synchronize_session=False)
    for lid, title, cat, cond, pickup, delivery, fee, days in listings:
        ts = now - timedelta(days=days)
        s.add(db.Listing(id=lid, seller_username='filterseller', title=title, description='Filter check row.',
                         price=10, original_price=None, category=cat, condition=cond, contact='WeChat: flt',
                         delivery_type='both' if pickup and delivery else 'delivery' if delivery else 'pickup',
                         pickup_available=pickup, delivery_available=delivery, delivery_fee=fee, status='active',
                         created_at=ts, updated_at=ts))
    for i, (wid, title, cat, cond) in enumerate(wanted):
        ts = now - timedelta(hours=i)
        s.add(db.WantedListing(id=wid, buyer_username='filterbuyer', title=title, description='Filter check post.',
                               category=cat, contact='', condition=cond, status='open', created_at=ts, updated_at=ts))
    s.commit()
print('seeded', len(listings), 'listings and', len(wanted), 'wanted posts')
