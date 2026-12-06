"""
Verify blind XP behavior end-to-end without the Flask app.
Exercises the functions directly against a temp SQLite database.
"""
import os, sys, uuid
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db, xp_db, tarot_db


def _patch(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    for mod in (tarot_db, xp_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    tarot_db.init_tarot_db()
    xp_db.init_xp_db()
    market_db.init_db()
    return engine


def _deal(seller='alice', buyer='bob'):
    listing_id = market_db.create_listing(
        seller, 'Test Item', 'desc', 10.0, 'other', '')
    market_db.mark_sold(listing_id, seller)
    deal = market_db.create_deal(listing_id, seller, buyer)
    return deal['id'], listing_id


@pytest.fixture
def db(tmp_path, monkeypatch):
    return _patch(tmp_path, monkeypatch)


def test_one_review_no_xp(db):
    """Submit one review; reviewee gets 0 XP (blind window active)."""
    market_db.db_create_user('alice', 'x', 'user')
    market_db.db_create_user('bob', 'x', 'user')
    deal_id, _ = _deal()

    market_db.post_review(deal_id, 'alice', 5, [])
    visible = market_db.revealed_reviews_for_deal(deal_id)
    for rv in visible:
        xp_db.award_review_xp(rv['to_user'], rv['rating'], rv['deal_id'])

    assert xp_db.get_xp('bob') == 0, 'Bob should have 0 XP — blind window still active'
    print('PASS: one review -> 0 XP')


def test_both_reviews_settle_xp(db):
    """Submit both reviews; both sides' XP settles at once."""
    market_db.db_create_user('alice', 'x', 'user')
    market_db.db_create_user('bob', 'x', 'user')
    deal_id, _ = _deal()

    # Alice reviews Bob (5 stars -> Bob gets +10)
    market_db.post_review(deal_id, 'alice', 5, [])
    for rv in market_db.revealed_reviews_for_deal(deal_id):
        xp_db.award_review_xp(rv['to_user'], rv['rating'], rv['deal_id'])
    assert xp_db.get_xp('bob') == 0

    # Bob reviews Alice (4 stars -> Alice gets +5) — now both visible
    market_db.post_review(deal_id, 'bob', 4, [])
    for rv in market_db.revealed_reviews_for_deal(deal_id):
        xp_db.award_review_xp(rv['to_user'], rv['rating'], rv['deal_id'])

    assert xp_db.get_xp('bob') == 10, f'Bob expected 10, got {xp_db.get_xp("bob")}'
    assert xp_db.get_xp('alice') == 5, f'Alice expected 5, got {xp_db.get_xp("alice")}'
    print('PASS: both reviews -> both sides settled')


def test_retry_no_double_pay(db):
    """Retrying the settlement loop does not double-pay."""
    market_db.db_create_user('alice', 'x', 'user')
    market_db.db_create_user('bob', 'x', 'user')
    deal_id, _ = _deal()

    market_db.post_review(deal_id, 'alice', 5, [])
    market_db.post_review(deal_id, 'bob', 4, [])

    for _ in range(3):  # run three times — idempotent
        for rv in market_db.revealed_reviews_for_deal(deal_id):
            xp_db.award_review_xp(rv['to_user'], rv['rating'], rv['deal_id'])

    assert xp_db.get_xp('bob') == 10
    assert xp_db.get_xp('alice') == 5
    print('PASS: retry -> no double-pay')


def test_7day_path(db, monkeypatch):
    """Alice reviews but Bob never does; after 7 days Bob's review is visible
    via lazy settlement in get_user_reviews."""
    market_db.db_create_user('alice', 'x', 'user')
    market_db.db_create_user('bob', 'x', 'user')
    deal_id, _ = _deal()

    market_db.post_review(deal_id, 'alice', 5, [])

    # Confirm not yet settled (blind)
    assert xp_db.get_xp('bob') == 0

    # Wind the clock forward: monkey-patch _review_visible to treat all as visible
    original_visible = market_db._review_visible
    monkeypatch.setattr(market_db, '_review_visible', lambda r, cp, now: True)

    data = market_db.get_reviews_for_user('bob')
    for rev in data['reviews']:
        if not rev.get('hidden'):
            xp_db.award_review_xp('bob', rev['rating'], rev['deal_id'])

    assert xp_db.get_xp('bob') == 10, f'Bob expected 10 after expiry, got {xp_db.get_xp("bob")}'
    print('PASS: 7-day path -> settled on profile read')


if __name__ == '__main__':
    import tempfile
    # Quick standalone run via pytest
    sys.exit(pytest.main([__file__, '-v']))
