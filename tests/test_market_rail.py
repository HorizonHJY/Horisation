"""Home rail slot rotation (`market_db.pick_rail_items`).

Run:  /opt/homebrew/bin/python3.11 -m pytest tests/test_market_rail.py -q

The bug these pin down: the `hot` no-repeat rule used to count impressions
from every slot. With ~19 active listings and three slots a day, every
candidate had been on the rail within three days, the exclusion became a
no-op, and `hot` fell back to raw view_count — the same listing for days.

Rules under test:
- hot never repeats a listing that held `hot` in the last three days, even
  when every candidate was shown in some slot in that window;
- listings with many shelf days (any slot, last 14 days) yield the hot slot
  to less-shown ones;
- fresh never repeats a listing that held `fresh` in the last three days,
  and hot history does not shrink the fresh pool;
- when every 14-day-new listing held `fresh` recently, the listing whose last
  `fresh` appearance is oldest (never shown first) wins;
- an empty history returns three distinct slots without crashing.
"""
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db


TODAY = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
DAY = TODAY.strftime('%Y-%m-%d')
SLOTS = ('hot', 'fresh', 'rotate')


def _day(offset):
    """YYYY-MM-DD for `offset` days before TODAY."""
    return (TODAY - timedelta(days=offset)).strftime('%Y-%m-%d')


@pytest.fixture
def session(monkeypatch):
    engine = create_engine('sqlite:///:memory:')
    db.Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(db, 'Session', sessions)
    db.db_create_user('seller', 'secret-password', 'user', display_name='Seller')
    yield sessions
    engine.dispose()


def _make_listing(sessions, name, *, views, age_days):
    """Active listing with one image, `views` view_count, created `age_days`
    ago. Returns its id. Title doubles as a readable handle in assertions."""
    lid = db.create_listing('seller', name, 'desc', 10.0, 'furniture', 'dm')
    with sessions() as s:
        row = s.get(db.Listing, lid)
        row.view_count = views
        row.created_at = TODAY - timedelta(days=age_days)
        s.add(db.ListingImage(listing_id=lid, r2_url=f'https://x/{name}.jpg', r2_key=name))
        s.commit()
    return lid


def _impress(sessions, listing_id, day, slot):
    with sessions() as s:
        s.add(db.RailImpression(listing_id=listing_id, day=day, slot=slot))
        s.commit()


def _picks(day=DAY, seed=0):
    return {it['slot']: it for it in db.pick_rail_items(day, seed=seed)}


def _nineteen(sessions):
    """19 candidates: L00 has the most views, L18 the fewest; L00–L05 are
    new (within 14 days), the rest are older. Returns ids in that order."""
    return [
        _make_listing(sessions, f'L{i:02d}', views=1000 - i * 10,
                      age_days=(2 + i) if i < 6 else (20 + i))
        for i in range(19)
    ]


def _full_history(sessions, ids, days=14, start_offset=1):
    """Thirteen/fourteen days of three impressions each, cycling the
    candidates so every listing was shown in more than one slot and every
    one of them appears inside the last three days. Returns {day: {slot: id}}."""
    history = {}
    n = 0
    for offset in range(start_offset + days - 1, start_offset - 1, -1):
        d = _day(offset)
        history[d] = {}
        for slot in SLOTS:
            lid = ids[n % len(ids)]
            _impress(sessions, lid, d, slot)
            history[d][slot] = lid
            n += 1
    return history


# ── Empty history ────────────────────────────────────────────────────────────

def test_empty_history_returns_three_distinct_slots(session):
    ids = _nineteen(session)
    picks = _picks()
    assert set(picks) == set(SLOTS)
    assert len({p['id'] for p in picks.values()}) == 3
    assert picks['hot']['id'] == ids[0]              # most views, nothing excluded
    assert picks['fresh']['id'] == ids[1]            # newest listing hot did not take
    for p in picks.values():
        assert p['slot'] in SLOTS


def test_no_candidates_returns_empty(session):
    assert db.pick_rail_items(DAY) == []


# ── Hot ──────────────────────────────────────────────────────────────────────

def test_hot_does_not_repeat_yesterdays_hot_with_full_all_slot_history(session):
    ids = _nineteen(session)
    history = _full_history(session, ids)
    # Every candidate was shown in more than one slot over the window, six
    # of them inside the three-day no-repeat window, and yesterday's hot pick
    # is also the highest-view listing — the setup where `hot` used to fall
    # back to "highest views wins again".
    recent = {lid for d in (_day(1), _day(2)) for lid in history[d].values()}
    assert len(recent) == 6
    yesterday_hot = history[_day(1)]['hot']
    with session() as s:
        s.get(db.Listing, yesterday_hot).view_count = 10_000
        s.commit()

    picks = _picks()
    assert picks['hot']['id'] != yesterday_hot
    recent_hot = {history[_day(o)]['hot'] for o in (1, 2)}
    assert picks['hot']['id'] not in recent_hot


def test_hot_changes_day_over_day_across_a_week(session):
    """Simulate the real loop: pick, record, next day. Hot must not be the
    same listing two days running once history is dense."""
    ids = _nineteen(session)
    _full_history(session, ids)
    seen_hot = []
    for offset in range(0, -7, -1):
        d = (TODAY - timedelta(days=offset)).strftime('%Y-%m-%d')
        picks = _picks(d)
        db.record_rail_impressions(d, [(slot, p['id']) for slot, p in picks.items()])
        seen_hot.append(picks['hot']['id'])
    for a, b in zip(seen_hot, seen_hot[1:]):
        assert a != b


def test_hot_prefers_less_shown_listing_over_shelf_hog(session):
    """A listing on the rail 9 of the last 14 days (never as hot) yields to a
    lower-view listing that was shown only once."""
    hog = _make_listing(session, 'hog', views=500, age_days=30)
    quiet = _make_listing(session, 'quiet', views=300, age_days=30)
    _make_listing(session, 'filler', views=1, age_days=30)
    for offset in range(4, 13):
        _impress(session, hog, _day(offset), 'rotate')
    _impress(session, quiet, _day(5), 'rotate')
    assert _picks()['hot']['id'] == quiet


def test_hot_days_on_rail_ignores_impressions_older_than_14_days(session):
    hog = _make_listing(session, 'hog', views=500, age_days=30)
    _make_listing(session, 'quiet', views=300, age_days=30)
    for offset in range(15, 25):
        _impress(session, hog, _day(offset), 'rotate')
    assert _picks()['hot']['id'] == hog


# ── Fresh ────────────────────────────────────────────────────────────────────

def test_fresh_does_not_repeat_a_recent_fresh_pick(session):
    ids = _nineteen(session)
    new_ids = ids[:6]
    # The three newest were all `fresh` within the last three days (today
    # included, so yesterday and the day before).
    for offset, lid in zip((1, 2, 2), new_ids[:3]):
        _impress(session, lid, _day(offset), 'fresh')
    picks = _picks()
    assert picks['fresh']['id'] not in new_ids[:3]
    assert picks['fresh']['id'] in new_ids           # still a 14-day-new listing
    assert picks['fresh']['id'] == new_ids[3]        # newest of what remains


def test_fresh_ignores_hot_history(session):
    """A new listing that held `hot` yesterday is still eligible for fresh —
    only `fresh` history excludes."""
    ids = _nineteen(session)
    newest = ids[0]
    _impress(session, newest, _day(1), 'hot')
    picks = _picks()
    assert picks['hot']['id'] != newest              # hot no-repeat
    assert picks['fresh']['id'] == newest            # fresh untouched


def test_fresh_falls_back_to_oldest_fresh_appearance(session):
    """Only two listings are 14-day-new and both held `fresh` in the last
    three days; every older listing has fresh history. The oldest last-fresh
    wins."""
    new_a = _make_listing(session, 'new_a', views=5, age_days=2)
    new_b = _make_listing(session, 'new_b', views=5, age_days=3)
    hot_pick = _make_listing(session, 'popular', views=900, age_days=40)
    old = [_make_listing(session, f'old{i}', views=10 + i, age_days=40 + i) for i in range(5)]
    _impress(session, new_a, _day(1), 'fresh')
    _impress(session, new_b, _day(2), 'fresh')
    # old0 fresh 4 days ago, old1 5 days ago, ..., old4 8 days ago (oldest).
    for i, lid in enumerate(old):
        _impress(session, lid, _day(4 + i), 'fresh')
    _impress(session, hot_pick, _day(9), 'fresh')    # oldest of all, but it takes hot
    picks = _picks()
    assert picks['hot']['id'] == hot_pick
    assert picks['fresh']['id'] == old[4]


def test_fresh_fallback_prefers_never_fresh_over_oldest_fresh(session):
    new_a = _make_listing(session, 'new_a', views=5, age_days=2)
    _make_listing(session, 'popular', views=900, age_days=40)
    shown = _make_listing(session, 'shown', views=10, age_days=40)
    never = _make_listing(session, 'never', views=1, age_days=60)
    _impress(session, new_a, _day(1), 'fresh')
    _impress(session, shown, _day(12), 'fresh')
    _impress(session, never, _day(1), 'hot')          # hot history must not count
    assert _picks()['fresh']['id'] == never


# ── Shape ────────────────────────────────────────────────────────────────────

def test_response_shape_unchanged(session):
    _nineteen(session)
    items = db.pick_rail_items(DAY)
    assert [it['slot'] for it in items] == list(SLOTS)
    for it in items:
        assert {'id', 'title', 'slot', 'view_count', 'created_at'} <= set(it)
