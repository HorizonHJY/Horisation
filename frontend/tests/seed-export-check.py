"""Seed the local SQLite store for the export / profile browser checks.

Run from the repo root with the same interpreter that runs Flask:
    LOCAL_DEV=1 python3 frontend/tests/seed-export-check.py http://127.0.0.1:5199

The argument is where sample photos are served from (any HTTP server with
lamp.jpg / chair.jpg / desk.jpg / shelf.jpg). Creates user `seller`
(password `seller-pass`, role horizon so the language switch is available
and the zh checks can run) with: two active listings (one with three photos,
one with no photo), one reserved, one sold and one paused, so the share
card must show exactly the two active rows and the profile the active +
reserved + sold rows in that order. `viewer` / `viewer-pass` and `nobody`
(no listings, for the empty state). Idempotent: wipes seller's rows first.
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Backend.Controller import market_db as db   # noqa: E402

photos = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:5199').rstrip('/')
db.init_db()
if not db.db_get_user('seller'):
    db.db_create_user('seller', 'seller-pass', 'horizon', email='seller@example.test', display_name='Seller 卖家')
else:
    db.db_update_user('seller', role='horizon')
if not db.db_get_user('viewer'):
    db.db_create_user('viewer', 'viewer-pass', 'user', email='viewer@example.test', display_name='Viewer')
# A third account with nothing listed: /u/<own name> redirects to /profile,
# so the empty state has to be read on someone else's page.
if not db.db_get_user('nobody'):
    db.db_create_user('nobody', 'nobody-pass', 'user', email='nobody@example.test', display_name='Nobody')

t0 = datetime.now(timezone.utc) - timedelta(days=5)
rows = [
    # (id, title, status, price, original, condition, pickup, delivery, fee, images, description)
    ('chk-sold-old', 'Old monitor 旧显示器', 'sold', 60, None, 'used_1y', True, False, None, ['desk'], 'Sold long ago.'),
    ('chk-active-old', 'Bookshelf 书架', 'active', 45.5, None, 'new', False, True, None, [], '宜家 Billy，白色，九成新。自提或免费配送到校内。'),
    ('chk-paused', 'Paused cooker 电饭煲', 'paused', 20, 30, 'used_6m', True, False, None, ['shelf'], 'Should never show.'),
    ('chk-reserved', 'Reserved coat 大衣', 'reserved', 25, 80, 'used_6m', True, True, 3, ['chair'], 'Held for a buyer.'),
    ('chk-sold-new', 'Sold chair 椅子', 'sold', 15, None, 'used_1y_plus', True, False, None, ['chair'], 'Gone yesterday.'),
    ('chk-active-new', 'Desk lamp 台灯 with a very long title that should wrap to a second line and then be cut', 'active', 12, 30,
     'used_6m', True, True, 5, ['lamp', 'chair', 'desk'],
     'Warm light, works fine. 九成新。这是一段很长的描述，用来测试中文自动换行以及省略号是否正常工作，再多写几个字看看效果如何。'),
]
with db.Session() as s:
    s.query(db.ListingImage).filter(db.ListingImage.listing_id.like('chk-%')).delete(synchronize_session=False)
    s.query(db.Listing).filter(db.Listing.id.like('chk-%')).delete(synchronize_session=False)
    for i, (lid, title, status, price, orig, cond, pickup, delivery, fee, imgs, desc) in enumerate(rows):
        s.add(db.Listing(id=lid, seller_username='seller', title=title, description=desc, price=price,
                         original_price=orig, category='furniture', condition=cond, contact='WeChat: seller_x',
                         delivery_type='both' if pickup and delivery else 'delivery' if delivery else 'pickup',
                         pickup_available=pickup, delivery_available=delivery, delivery_fee=fee, status=status,
                         reserved_for='viewer' if status == 'reserved' else None,
                         created_at=t0 + timedelta(hours=i), updated_at=t0 + timedelta(hours=i)))
        for order, name in enumerate(imgs):
            s.add(db.ListingImage(listing_id=lid, r2_url=f'{photos}/{name}.jpg', r2_key=f'check/{name}.jpg', display_order=order))
    s.commit()
print('seeded', len(rows), 'listings for seller; photos from', photos)
