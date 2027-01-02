"""
market_db.py
SQLAlchemy models and helper functions for all persistent data.
Database: _data/market.db (SQLite, auto-created on init_db()).
Designed for easy migration to PostgreSQL: swap the engine URL only.
"""

import os
import json
import uuid
import hashlib
import zoneinfo
import re
import unicodedata
from html import unescape
from html.parser import HTMLParser
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta, date as _date_cls
from typing import Optional, List

from sqlalchemy import (
    create_engine, Column, String, Text, Float, Integer, DateTime, Date, ForeignKey, Boolean, text, func,
    UniqueConstraint, Index, or_, and_, case, select, union_all, inspect,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import aliased, column_property, declarative_base, selectinload, sessionmaker, relationship

from Backend.Service.recurrence import advance_due, parse_days
from Backend.Service.stickers import clip as clip_stickers

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH  = os.path.join(BASE_DIR, '_data', 'market.db')

engine  = create_engine(f'sqlite:///{DB_PATH}', echo=False)
Session = sessionmaker(bind=engine)
Base    = declarative_base()


# ── Models ────────────────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = 'user'

    id              = Column(Integer, primary_key=True, autoincrement=True)
    username        = Column(String(100), unique=True, nullable=False, index=True)
    password        = Column(String(255), nullable=False)
    role            = Column(String(50),  nullable=False, default='user')
    email           = Column(String(200), default='')
    lang            = Column(String(2), nullable=False, default='', server_default='')
    theme           = Column(String(6), nullable=False, default='', server_default='')
    temp_unit       = Column(String(1), nullable=False, default='', server_default='')
    pet_roam        = Column(String(3), nullable=False, default='', server_default='')
    display_name    = Column(String(100), default='')
    is_active       = Column(Boolean, default=True)
    avatar_url      = Column(String(500), nullable=True)
    contact_info    = Column(Text, nullable=True)   # legacy, kept for migration
    contact_hidden  = Column(Boolean, default=False)
    contact_visibility = Column(String(16), nullable=False, default='private', server_default='private')
    address2        = Column(String(200), nullable=False, default='', server_default='')
    wechat          = Column(String(200), nullable=True)
    phone           = Column(String(50),  nullable=True)
    address         = Column(Text, nullable=True)
    postal_code     = Column(String(20),  nullable=True)
    fx_qualified    = Column(Boolean, nullable=False, default=False)
    bio             = Column(String(160), nullable=False, default='')
    # Account tab. gender is one of GENDERS ('' = unset); birthday is owner-only
    # and only ever leaves the server as the derived zodiac sign.
    gender          = Column(String(20), nullable=False, default='', server_default='')
    birthday        = Column(Date, nullable=True)
    zodiac_visible  = Column(Boolean, nullable=False, default=True, server_default='1')
    created_at      = Column(DateTime, default=lambda: datetime.utcnow())
    # Last authenticated request, naive UTC, written at most once a minute
    # (Backend/Service/activity.py). Admin-only: it is deliberately left out
    # of _user_to_dict so no profile, list or self payload can carry it.
    last_seen_at    = Column(DateTime, nullable=True)
    deleted_at      = Column(DateTime, nullable=True)
    terms_accepted_at = Column(DateTime, nullable=True)
    ai_consent_at   = Column(DateTime, nullable=True)
    suspended_until = Column(DateTime, nullable=True)


# Values the Account tab offers; '' means the person has not picked one.
GENDERS = ('', 'male', 'female', 'nonbinary', 'undisclosed')


class ContactVisibilityUser(Base):
    __tablename__ = 'contact_visibility_users'
    __table_args__ = (UniqueConstraint('owner_username', 'viewer_username'),)

    id = Column(Integer, primary_key=True)
    owner_username = Column(String(100), nullable=False, index=True)
    viewer_username = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime, default=lambda: datetime.utcnow())


class UserSession(Base):
    __tablename__ = 'session'

    token      = Column(String(64), primary_key=True)
    username   = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime, default=lambda: datetime.utcnow())
    expires_at = Column(DateTime, nullable=False)


class Listing(Base):
    __tablename__ = 'listings'

    id               = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    seller_username  = Column(String(100), nullable=False, index=True)
    title            = Column(String(100), nullable=False)
    description      = Column(Text, nullable=False)
    price            = Column(Float, nullable=False)
    category         = Column(String(50), nullable=False, default='other')
    # 新旧度: new / used_6m / used_1y / used_1y_plus. Legacy rows backfill to 'new'.
    condition        = Column(String(20), nullable=False, default='new')
    contact          = Column(String(200), nullable=False)
    negotiable       = Column(Boolean, nullable=False, default=False, server_default='0')
    original_price   = Column(Float, nullable=True)
    # Legacy single-field flavour: 'pickup' / 'delivery' / 'both'. Kept
    # read-only while new installs write to the two boolean columns below;
    # removed in a later migration once nothing still reads it.
    delivery_type    = Column(String(20), nullable=False, default='pickup')
    pickup_available   = Column(Boolean, nullable=False, default=True)
    delivery_available = Column(Boolean, nullable=False, default=False)
    delivery_fee     = Column(Float, nullable=True)
    status           = Column(String(20), nullable=False, default='active')  # active / reserved / paused / sold / removed
    # Who a reserved listing is held for. NULL = reserved with no named
    # buyer (the old flag-only behaviour). Set from the chat "Reserve for
    # them" action; cleared on unreserve / restore; read by mark_sold to
    # open the deal without asking the seller again.
    reserved_for     = Column(String(80), nullable=True)
    view_count       = Column(Integer,   nullable=False, default=0)
    click_count      = Column(Integer,   nullable=False, default=0)
    created_at       = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at       = Column(DateTime, nullable=False,
                              default=lambda: datetime.now(timezone.utc),
                              onupdate=lambda: datetime.now(timezone.utc))

    images = relationship('ListingImage', back_populates='listing',
                          cascade='all, delete-orphan', order_by='ListingImage.display_order')


class ListingOffer(Base):
    """A pre-sale proposal; accepting reserves rather than selling the listing."""
    __tablename__ = 'listing_offers'
    __table_args__ = (Index('ix_listing_offers_listing_status', 'listing_id', 'status'),)

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    listing_id = Column(String(36), nullable=False, index=True)
    seller = Column(String(100), nullable=False, index=True)
    buyer = Column(String(100), nullable=False, index=True)
    amount = Column(Float, nullable=False)
    list_price = Column(Float, nullable=False)
    message = Column(String(200), nullable=True)
    status = Column(String(20), nullable=False, default='pending', index=True)
    decline_reason = Column(String(30), nullable=True)
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.utcnow())
    responded_at = Column(DateTime, nullable=True)


# ── Message board colour palette (单一事实源) ────────────────────────────────
# The author picks one of these for the left-side 3px bar and their own name.
# Dark-theme values are each hue lifted ≈12% (eyeballed per key, not CSS filter)
# so they stay readable on #1e1e1e. Lv2 (老村民, xp ≥ 100) 起解锁，低等级仅能存
# 'default'。扩充色板必在这里改，前后端不再各存一份色值。
POST_COLORS = [
    {'key': 'default', 'label': '墨色', 'light': '#1a1a1a', 'dark': '#d7d7d7'},
    {'key': 'blue',    'label': '海蓝', 'light': '#6b9cdb', 'dark': '#8bb3e4'},
    {'key': 'green',   'label': '松绿', 'light': '#5b8c5a', 'dark': '#7fa87e'},
    {'key': 'clay',    'label': '陶土', 'light': '#a86b4c', 'dark': '#c08a6e'},
    {'key': 'plum',    'label': '梅紫', 'light': '#8b5fbf', 'dark': '#a583d0'},
    {'key': 'rose',    'label': '玫瑰', 'light': '#c06b7a', 'dark': '#d28e9a'},
    {'key': 'teal',    'label': '青灰', 'light': '#3f8f8a', 'dark': '#66aba6'},
    {'key': 'amber',   'label': '芥黄', 'light': '#c8892f', 'dark': '#d6a357'},
]
COLOR_KEYS = {c['key'] for c in POST_COLORS}
DEFAULT_COLOR_KEY = 'default'
ANON_DAILY_LIMIT = 3


class AnonymousLimitReached(ValueError):
    pass


class Message(Base):
    __tablename__ = 'messages'

    id           = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username     = Column(String(100), nullable=False, index=True)
    display_name = Column(String(100), nullable=False)
    content      = Column(Text, nullable=False)
    reply_to_id  = Column(String(36), nullable=True)   # direct parent message id
    thread_id    = Column(String(36), nullable=True, index=True)  # top-level message id (NULL for top-level)
    like_count   = Column(Integer, nullable=False, default=0)
    color_key    = Column(String(20), nullable=False, default=DEFAULT_COLOR_KEY)
    is_anonymous = Column(Boolean, nullable=False, default=False, server_default='0')
    created_at   = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class MessageLike(Base):
    """Tracks which users liked which messages (prevents double-liking)."""
    __tablename__ = 'message_likes'

    id         = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(String(36), nullable=False, index=True)
    username   = Column(String(100), nullable=False)


class GameRoom(Base):
    __tablename__ = 'game_rooms'

    id           = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name         = Column(String(50),  nullable=False)
    host         = Column(String(100), nullable=False)   # who may remove the other player
    player2      = Column(String(100), nullable=True)    # colours are in `state`, they swap
    status       = Column(String(20),  nullable=False, default='waiting')  # waiting/playing/finished
    board        = Column(Text, nullable=False, default=lambda: json.dumps([None]*225))
    current_turn = Column(String(100), nullable=True)
    winner       = Column(String(100), nullable=True)
    win_cells    = Column(Text, nullable=False, default='[]')
    created_at   = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    # Everything else about the game, as JSON. Rules: Backend/Service/gomoku.py;
    # reads, writes and the column migration: gomoku_db.py.
    state        = Column(Text, nullable=False, default='{}', server_default='{}')
    rev          = Column(Integer, nullable=False, default=0, server_default='0')


class ListingImage(Base):
    __tablename__ = 'listing_images'

    id            = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    listing_id    = Column(String(36), ForeignKey('listings.id'), nullable=False, index=True)
    r2_url        = Column(String(500), nullable=False)
    r2_key        = Column(String(500), nullable=False)
    display_order = Column(Integer, nullable=False, default=0)

    listing = relationship('Listing', back_populates='images')


class RailImpression(Base):
    """One row per listing / per day / per slot it was shown in on the home
    rail. Used by the rotate slot to pick items that have been on the shelf
    the fewest days in the last 14 — so the shop rotates instead of showing
    the same three for weeks. UNIQUE(listing_id, day, slot) keeps repeated
    /rail calls on the same day idempotent.
    """
    __tablename__ = 'rail_impressions'

    id         = Column(Integer, primary_key=True, autoincrement=True)
    listing_id = Column(String(36), nullable=False, index=True)
    day        = Column(String(10), nullable=False, index=True)  # YYYY-MM-DD, local Chicago
    slot       = Column(String(10), nullable=False)              # hot / fresh / rotate
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        UniqueConstraint('listing_id', 'day', 'slot', name='uq_rail_impressions_listing_day_slot'),
    )


CLICK_SOURCES = {'rail', 'category', 'search', 'profile', 'deep_link', 'other'}


class ListingClick(Base):
    __tablename__ = 'listing_clicks'

    id         = Column(Integer, primary_key=True, autoincrement=True)
    listing_id = Column(String(36), nullable=False, index=True)
    username   = Column(String(100), nullable=True, index=True)
    source     = Column(String(20), nullable=False)
    ip_hash    = Column(String(32), nullable=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)


class ListingFavorite(Base):
    """A member's saved listing. Who saved is private: only that member reads
    the row. How many saved a listing is public (`Listing.favorite_count`)."""
    __tablename__ = 'listing_favorites'

    id         = Column(Integer, primary_key=True, autoincrement=True)
    username   = Column(String(100), nullable=False)    # the unique constraint is its index
    listing_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        UniqueConstraint('username', 'listing_id', name='uq_listing_favorites_user_listing'),
    )


# How many members saved a listing, read with every Listing row in its own
# SELECT. Correlated to the listing only, so a join with ListingFavorite
# (get_favorites) still counts every saver.
Listing.favorite_count = column_property(
    select(func.count(ListingFavorite.id))
    .where(ListingFavorite.listing_id == Listing.id)
    .correlate_except(ListingFavorite)
    .scalar_subquery(),
)


class Category(Base):
    __tablename__ = 'categories'

    slug   = Column(String(50),  primary_key=True)
    # `label` is the English primary; `label_zh` is the optional Chinese accent.
    # The interface language is English (see PRODUCT.md), so Chinese renders as
    # a smaller companion and never as the only name a category has.
    label    = Column(String(100), nullable=False)
    label_zh = Column(String(100), nullable=True)
    order    = Column(Integer,     nullable=False, default=0)
    active   = Column(Boolean,     nullable=False, default=True)
    icon     = Column(String(50),  nullable=False, default='fa-tag')


class SiteSetting(Base):
    """One value for the whole site, by name. No row = the default."""
    __tablename__ = 'site_settings'

    key   = Column(String(50),  primary_key=True)
    value = Column(String(200), nullable=False)


# Fixed memo types (slug -> Font Awesome icon). The slug is what the `type`
# column stores; labels live in the frontend dictionary. `todo` was folded
# into `general` by _migrate_memo_repeat, so it is not in this list.
MEMO_TYPES = {
    'general':  'fa-circle',
    'study':    'fa-book',
    'fitness':  'fa-dumbbell',
    'work':     'fa-briefcase',
    'errand':   'fa-shopping-bag',
    'grocery':  'fa-shopping-cart',
    'bill':     'fa-file-invoice-dollar',
    'health':   'fa-heartbeat',
    'social':   'fa-user-friends',
    'idea':     'fa-lightbulb',
    'reminder': 'fa-bell',
}


class Memo(Base):
    """A memo is a task. The name stayed for backward compatibility with
    existing callers and the stored table; the data model is task-shaped.
    """
    __tablename__ = 'memos'

    id           = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username     = Column(String(100), nullable=False, index=True)
    content      = Column(Text, nullable=False)
    type         = Column(String(50), nullable=False, default='general')
    priority     = Column(String(20), nullable=False, default='normal')
    status       = Column(String(20), nullable=False, default='active')
    tags         = Column(Text, nullable=False, default='[]')   # JSON list
    # due_date is an ISO date string (YYYY-MM-DD). Kept as text so existing
    # rows without a value remain readable; business layer normalises on write.
    due_date     = Column(String(50), nullable=True)
    # Optional time of day, 'HH:MM' (24h). Kept in its own column so the
    # today / tomorrow / week views keep comparing due_date to YYYY-MM-DD.
    due_time     = Column(String(5), nullable=True)
    # Project / list the task belongs to. Null means "Inbox" (the default
    # dumping ground, same idea as TickTick). list_id joins MemoList.id;
    # list_name is a denormalised cache so the list view does not need a join
    # on every read.
    list_id      = Column(String(36), nullable=True, index=True)
    list_name    = Column(String(120), nullable=True)
    # Repeat (Apple-Calendar style). kind: none | days | weekdays | months.
    # interval: every N days, weeks (weekdays) or months (12 = yearly).
    # days: ISO weekdays as a sorted comma string ('1,3,5'), or for months the
    # one day of the month.
    # Completing a repeating memo marks this row done and inserts the next
    # occurrence (see complete_memo / Backend/Service/recurrence.py).
    repeat_kind     = Column(String(10), nullable=False, default='none', server_default='none')
    repeat_interval = Column(Integer, nullable=False, default=1, server_default='1')
    repeat_days     = Column(String(13), nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at   = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at   = Column(DateTime, nullable=False,
                          default=lambda: datetime.now(timezone.utc),
                          onupdate=lambda: datetime.now(timezone.utc))


class MemoList(Base):
    """A user-owned project that groups memos. Fixed time views (today,
    tomorrow, planned, calendar, completed) live in the view layer, not
    here; MemoList rows are the custom ones a user creates.
    """
    __tablename__ = 'memo_lists'

    id         = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username   = Column(String(100), nullable=False, index=True)
    name       = Column(String(120), nullable=False)
    color      = Column(String(16), nullable=False, default='#6b7280')  # hex tint
    sort_order = Column(Integer,    nullable=False, default=0)
    created_at = Column(DateTime,   nullable=False, default=lambda: datetime.now(timezone.utc))


# ── Init ──────────────────────────────────────────────────────────────────────

class MarketMeetup(Base):
    """Proposed face-to-face meeting between a buyer and a seller for a listing."""
    __tablename__ = 'market_meetups'

    id          = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    listing_id  = Column(String(36), nullable=False, index=True)
    seller      = Column(String(100), nullable=False)
    buyer       = Column(String(100), nullable=False)
    proposed_by = Column(String(100), nullable=False)
    at          = Column(DateTime, nullable=False)  # naive UTC
    # pending / accepted / declined / cancelled / superseded. Only the first
    # two are "live"; a newer proposal for the same listing + pair marks the
    # older live row superseded, either party may cancel a live row.
    status      = Column(String(20), nullable=False, default='pending')
    notified_at = Column(DateTime, nullable=True)   # set once reminder fires; dedupe flag
    created_at  = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


def init_db():
    """Create tables if they don't exist. Called once at app startup."""
    # create_all looks first and creates second: a worker that loses the race for
    # a new table looks again (as in poll_db).
    for attempt in range(5):
        try:
            Base.metadata.create_all(engine)
            break
        except OperationalError as exc:
            if 'already exists' not in str(exc).lower() or attempt == 4:
                raise
    _migrate_columns()
    _migrate_memo_due_time()
    _migrate_memo_repeat()
    _migrate_group_columns()
    _migrate_sublets_housing()
    _migrate_from_json()
    _seed_categories()
    _migrate_category_labels()
    _migrate_listing_categories()
    _migrate_group_categories()


def _migrate_sublets_housing():
    """Add housing columns to the sublets table and relax end_date to NULL.

    SQLite cannot alter an existing column's NOT NULL constraint, so when
    the live schema still has end_date NOT NULL the whole table is rebuilt
    inside one transaction: create sublets_new with the target schema, copy
    every column across, drop the old table, rename. Image rows reference
    the id (unchanged), so the relationship survives. Idempotent — a fresh
    database created from the model already matches the target shape and
    the rebuild branch is skipped.
    """
    with engine.connect() as conn:
        # Match _migrate_columns(): take the write lock before any reflection
        # query so the table cannot change between inspect() and the rebuild.
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')

        cols = {c['name']: c for c in inspect(conn).get_columns('sublets')}
        if not cols:
            conn.commit()
            return  # table not yet created (first boot handles it via create_all)

        # Idempotent column adds for pre-existing tables.
        if 'listing_type' not in cols:
            conn.execute(text(
                "ALTER TABLE sublets ADD COLUMN listing_type VARCHAR(20) NOT NULL DEFAULT 'sublet'"
            ))
        if 'lease_months' not in cols:
            conn.execute(text(
                "ALTER TABLE sublets ADD COLUMN lease_months INTEGER"
            ))

        # Re-read after adds, then decide whether to rebuild for end_date NULL.
        cols = {c['name']: c for c in inspect(conn).get_columns('sublets')}
        end_col = cols.get('end_date')
        needs_rebuild = bool(end_col and end_col.get('nullable') is False)

        if needs_rebuild:
            # Full-table copy preserves rows and IDs; image rows join by id.
            conn.execute(text(
                "CREATE TABLE sublets_new ("
                "id VARCHAR(36) NOT NULL PRIMARY KEY,"
                "owner_username VARCHAR(100) NOT NULL,"
                "listing_type VARCHAR(20) NOT NULL DEFAULT 'sublet',"
                "apartment VARCHAR(100) NOT NULL,"
                "rent FLOAT NOT NULL,"
                "start_date DATE NOT NULL,"
                "end_date DATE,"
                "lease_months INTEGER,"
                "layout VARCHAR(20) NOT NULL DEFAULT 'other',"
                "area VARCHAR(100) NOT NULL DEFAULT '',"
                "furnished VARCHAR(20) NOT NULL DEFAULT 'no',"
                "description TEXT NOT NULL DEFAULT '',"
                "contact VARCHAR(200) NOT NULL DEFAULT '',"
                "status VARCHAR(20) NOT NULL DEFAULT 'open',"
                "created_at DATETIME NOT NULL,"
                "updated_at DATETIME NOT NULL"
                ")"
            ))
            conn.execute(text(
                "INSERT INTO sublets_new (id, owner_username, listing_type, apartment, rent, "
                "start_date, end_date, lease_months, layout, area, furnished, description, "
                "contact, status, created_at, updated_at) "
                "SELECT id, owner_username, "
                "COALESCE(listing_type, 'sublet'), "
                "apartment, rent, start_date, end_date, lease_months, layout, area, furnished, "
                "description, contact, status, created_at, updated_at FROM sublets"
            ))
            conn.execute(text('DROP TABLE sublets'))
            conn.execute(text('ALTER TABLE sublets_new RENAME TO sublets'))
            conn.execute(text('CREATE INDEX ix_sublets_owner_username ON sublets (owner_username)'))

        conn.commit()


def _migrate_columns():
    """Idempotently add new columns to existing tables."""
    stmts = [
        "ALTER TABLE listings ADD COLUMN negotiable INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE listings ADD COLUMN original_price REAL",
        "ALTER TABLE listings ADD COLUMN delivery_type TEXT NOT NULL DEFAULT 'pickup'",
        "ALTER TABLE listings ADD COLUMN delivery_fee REAL",
        "ALTER TABLE listings ADD COLUMN pickup_available INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE listings ADD COLUMN delivery_available INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE listings ADD COLUMN condition TEXT NOT NULL DEFAULT 'new'",
        "ALTER TABLE friend_requests ADD COLUMN message TEXT",
        "ALTER TABLE user ADD COLUMN lang VARCHAR(2) NOT NULL DEFAULT ''",
        "ALTER TABLE user ADD COLUMN theme VARCHAR(6) NOT NULL DEFAULT ''",
        "ALTER TABLE user ADD COLUMN temp_unit VARCHAR(1) NOT NULL DEFAULT ''",
        "ALTER TABLE user ADD COLUMN pet_roam VARCHAR(3) NOT NULL DEFAULT ''",
        "ALTER TABLE user ADD COLUMN contact_hidden BOOLEAN DEFAULT 0",
        "ALTER TABLE user ADD COLUMN contact_visibility VARCHAR(16) NOT NULL DEFAULT 'private'",
        "ALTER TABLE user ADD COLUMN address2 VARCHAR(200) NOT NULL DEFAULT ''",
        "ALTER TABLE user ADD COLUMN wechat TEXT",
        "ALTER TABLE user ADD COLUMN phone TEXT",
        "ALTER TABLE user ADD COLUMN address TEXT",
        "ALTER TABLE user ADD COLUMN postal_code TEXT",
        "ALTER TABLE listings ADD COLUMN view_count INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE listings ADD COLUMN click_count INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE categories ADD COLUMN icon TEXT NOT NULL DEFAULT 'fa-tag'",
        "ALTER TABLE categories ADD COLUMN label_zh TEXT",
        "ALTER TABLE messages ADD COLUMN reply_to_id TEXT",
        "ALTER TABLE messages ADD COLUMN thread_id TEXT",
        "ALTER TABLE messages ADD COLUMN like_count INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE messages ADD COLUMN color_key TEXT NOT NULL DEFAULT 'default'",
        "ALTER TABLE messages ADD COLUMN is_anonymous INTEGER NOT NULL DEFAULT 0",

        "ALTER TABLE user ADD COLUMN fx_qualified INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE user ADD COLUMN bio TEXT DEFAULT ''",
        "ALTER TABLE user ADD COLUMN gender VARCHAR(20) NOT NULL DEFAULT ''",
        "ALTER TABLE user ADD COLUMN birthday DATE",
        "ALTER TABLE user ADD COLUMN zodiac_visible INTEGER NOT NULL DEFAULT 1",

        # Memo → Task upgrade. list_id/list_name slot each memo into a
        # user-created project; null means Inbox (no list).
        "ALTER TABLE memos ADD COLUMN list_id TEXT",
        "ALTER TABLE memos ADD COLUMN list_name TEXT",

        # Reserved-for-a-buyer: the chat "Reserve for them" action records
        # who the hold is for so mark_sold can open the deal automatically.
        "ALTER TABLE listings ADD COLUMN reserved_for TEXT",

        # Activity: when the person last made an authenticated request.
        "ALTER TABLE user ADD COLUMN last_seen_at DATETIME",

        # iOS Phase 1: tombstone, legal consent, and moderation state.
        "ALTER TABLE user ADD COLUMN deleted_at DATETIME",
        "ALTER TABLE user ADD COLUMN terms_accepted_at DATETIME",
        "ALTER TABLE user ADD COLUMN ai_consent_at DATETIME",
        "ALTER TABLE user ADD COLUMN suspended_until DATETIME",

        # Quoted replies and recall in private chat.
        "ALTER TABLE private_chat_messages ADD COLUMN reply_to_id VARCHAR(36)",
        "ALTER TABLE private_chat_messages ADD COLUMN deleted_at DATETIME",

        # Private remarks on a friend, one per side of the pair.
        "ALTER TABLE friendships ADD COLUMN remark_a VARCHAR(30)",
        "ALTER TABLE friendships ADD COLUMN remark_b VARCHAR(30)",
        "ALTER TABLE chat_read ADD COLUMN cleared_at DATETIME",
    ]
    with Session() as s:
        for stmt in stmts:
            try:
                s.execute(text(stmt))
                s.commit()
            except Exception:
                pass  # column already exists
        # The admin activity card orders by this column; IF NOT EXISTS keeps
        # the statement idempotent on every boot.
        s.execute(text('CREATE INDEX IF NOT EXISTS idx_user_last_seen ON user(last_seen_at)'))
        s.commit()

    # One-shot backfill: translate the legacy delivery_type enum into the
    # pickup/delivery boolean pair for every row where the booleans still
    # hold the default (pickup=1, delivery=0). Idempotent: a row that was
    # already migrated will not trip the WHERE clause because its booleans
    # already match the enum. New rows go through the application layer and
    # do not need this.
    with Session() as s:
        try:
            s.execute(text(
                "UPDATE listings SET pickup_available = CASE "
                "WHEN delivery_type IN ('pickup', 'both') THEN 1 ELSE 0 END, "
                "delivery_available = CASE "
                "WHEN delivery_type IN ('delivery', 'both') THEN 1 ELSE 0 END "
                "WHERE pickup_available = 1 AND delivery_available = 0 "
                "AND delivery_type <> 'pickup'"
            ))
            s.commit()
        except Exception:
            pass


def _migrate_memo_due_time():
    """Add memos.due_time (optional 'HH:MM') to a pre-existing table.

    Idempotent: PRAGMA table_info first, ALTER TABLE only when the column
    is missing. A fresh database already has it via create_all.
    """
    with engine.connect() as conn:
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')
            rows = conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall()
            existing = {r[1] for r in rows}
        else:
            existing = {c['name'] for c in inspect(conn).get_columns('memos')}
        if existing and 'due_time' not in existing:
            conn.execute(text('ALTER TABLE memos ADD COLUMN due_time VARCHAR(5)'))
        conn.commit()


_MEMO_REPEAT_COLUMNS = (
    ('repeat_kind',     "VARCHAR(10) NOT NULL DEFAULT 'none'"),
    ('repeat_interval', 'INTEGER NOT NULL DEFAULT 1'),
    ('repeat_days',     'VARCHAR(13)'),
)


def _migrate_memo_repeat():
    """Add the memos.repeat_* columns and fold the retired `todo` type into
    `general`.

    Idempotent: each ALTER TABLE runs only when its column is missing (PRAGMA
    table_info on SQLite, the inspector elsewhere); the UPDATE matches zero
    rows on every run after the first. A fresh database already has the
    columns via create_all and no `todo` rows, so the whole thing is a no-op.
    """
    with engine.connect() as conn:
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')
            rows = conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall()
            existing = {r[1] for r in rows}
        else:
            existing = {c['name'] for c in inspect(conn).get_columns('memos')}
        if existing:
            for name, ddl in _MEMO_REPEAT_COLUMNS:
                if name not in existing:
                    conn.execute(text(f'ALTER TABLE memos ADD COLUMN {name} {ddl}'))
            conn.execute(text("UPDATE memos SET type = 'general' WHERE type = 'todo'"))
        conn.commit()


def _migrate_group_columns():
    """Preserve v1 privacy once; SQL defaults apply public/request to new rows."""
    additions = {
        'groups': {
            'description': 'TEXT', 'recruit': 'TEXT', 'category': 'VARCHAR(40)',
            'cover_url': 'TEXT', 'cover_key': 'TEXT',
            'visibility': "VARCHAR(10) NOT NULL DEFAULT 'public'",
            'join_policy': "VARCHAR(10) NOT NULL DEFAULT 'request'",
            'max_members': 'INTEGER', 'updated_at': 'DATETIME', 'archived_at': 'DATETIME',
        },
        'group_messages': {
            'kind': "VARCHAR(10) NOT NULL DEFAULT 'text'", 'deleted_at': 'DATETIME',
            'reply_to_id': 'VARCHAR(36)',
        },
        'group_members': {'last_read_at': 'DATETIME'},
    }
    with engine.connect() as conn:
        # Begin once, before inspecting or changing the SQLite schema.
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')
        for table, columns in additions.items():
            existing = {c['name'] for c in inspect(conn).get_columns(table)}
            for name, definition in columns.items():
                if name in existing:
                    continue
                conn.execute(text(f'ALTER TABLE {table} ADD COLUMN {name} {definition}'))
                if name in ('visibility', 'join_policy'):
                    legacy = 'private' if name == 'visibility' else 'invite'
                    conn.execute(text(f'UPDATE groups SET {name} = :legacy'), {'legacy': legacy})
                if name == 'last_read_at':
                    # Counting starts now: everything said before this column
                    # existed would otherwise turn up as unread on day one.
                    conn.execute(text('UPDATE group_members SET last_read_at = :now'),
                                 {'now': datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S.%f')})

        if conn.dialect.name == 'sqlite':
            conn.execute(text(
                'CREATE UNIQUE INDEX IF NOT EXISTS uq_group_join_requests_pending '
                "ON group_join_requests (group_id, username) WHERE status = 'pending'"
            ))
        conn.commit()


# slug -> (English label, Chinese accent). Also used to repair rows seeded
# before the bilingual split, which stored Chinese in the `label` column.
DEFAULT_CATEGORY_LABELS = {
    'clothing':    ('Clothing',    '衣服'),
    'furniture':   ('Furniture',   '家具'),
    'kitchen':     ('Kitchen',     '厨具'),
    'electronics': ('Electronics', '电子产品'),
    'decor':       ('Decor',       '家居装饰'),
    'accessories': ('Accessories', '饰品'),
    'sports':      ('Sports',      '运动用品'),
    'living':      ('Living',      '日用'),
    'beauty':      ('Beauty',      '美妆'),
    'leisure':     ('Leisure',     '休闲'),
    'books':       ('Books',       '书籍'),
    'other':       ('Other',       '其他'),
}


def _seed_categories():
    """Insert default categories if the table is empty."""
    defaults = [
        ('clothing',    1,  True),
        ('electronics', 2,  True),
        ('kitchen',     3,  True),
        ('furniture',   4,  True),
        ('decor',       5,  True),
        ('accessories', 6,  True),
        ('sports',      7,  True),
        ('living',      8,  True),
        ('beauty',      10, True),
        ('leisure',     9,  True),
        ('books',       98, False),
        ('other',       99, False),
    ]
    icons = {
        'clothing': 'fa-tshirt', 'furniture': 'fa-couch', 'kitchen': 'fa-utensils',
        'electronics': 'fa-laptop', 'beauty': 'fa-spa', 'books': 'fa-book', 'other': 'fa-box',
        'decor': 'fa-mug-hot', 'accessories': 'fa-gem',
        'sports': 'fa-table-tennis-paddle-ball', 'living': 'fa-house-chimney', 'leisure': 'fa-gamepad',
    }
    with Session() as s:
        if s.query(Category).count() > 0:
            # Not the first run: still backfill any newly added slugs so a
            # redeploy doesn't require manually touching the categories table.
            existing = {c.slug for c in s.query(Category).all()}
            max_order = max((c.order for c in s.query(Category).all()), default=0)
            added = False
            for slug, order, active in defaults:
                if slug in existing:
                    continue
                label, label_zh = DEFAULT_CATEGORY_LABELS[slug]
                s.add(Category(slug=slug, label=label, label_zh=label_zh,
                               order=order, active=active, icon=icons.get(slug, 'fa-tag')))
                added = True
            if added:
                s.commit()
            return
        for slug, order, active in defaults:
            label, label_zh = DEFAULT_CATEGORY_LABELS[slug]
            s.add(Category(slug=slug, label=label, label_zh=label_zh,
                           order=order, active=active, icon=icons.get(slug, 'fa-tag')))
        s.commit()


def _has_cjk(value: str) -> bool:
    return any('一' <= ch <= '鿿' for ch in (value or ''))


def _migrate_category_labels():
    """One-time repair for categories created before `label` became English-only.

    Rows seeded earlier stored Chinese in `label`, which made the card badge and
    the filter pill disagree on screen. Known slugs get their documented pair;
    unknown admin-created rows keep their Chinese as the accent and fall back to
    a readable name derived from the slug, which an admin can then correct.
    """
    with Session() as s:
        rows = s.query(Category).all()
        changed = False
        for row in rows:
            if row.label_zh:
                continue                      # already migrated or already bilingual
            known = DEFAULT_CATEGORY_LABELS.get(row.slug)
            if known:
                # A built-in category gets its documented pair. The English name
                # is only overwritten when the column still holds Chinese, so an
                # admin's own wording survives.
                known_en, known_zh = known
                if _has_cjk(row.label):
                    row.label = known_en
                row.label_zh = known_zh
            elif _has_cjk(row.label):
                # Admin-created row whose only name is Chinese: keep it as the
                # accent and leave a readable English name to be corrected.
                row.label_zh = row.label
                row.label = row.slug.replace('_', ' ').replace('-', ' ').title()
            else:
                continue                      # English-only custom category — nothing to do
            changed = True
        if changed:
            s.commit()


def _migrate_listing_categories():
    """One-time repair for listings whose category slug is wrong.

    On the live table today (34 listings, 2026-11-03):
    - "lving" is a typo of "living" (13 rows).
    - Six "beauty" rows are actually tattoo stickers → accessories.
    - A few "clothing" and "other" rows are earrings / sports gear / fridge
      magnets that now have their own slug.
    - Anything whose slug is not in the registry at all gets other.

    Idempotent: the WHERE clauses only hit rows that still have the old slug,
    and a redeploy after a correct re-categorisation will leave those alone.
    """
    with Session() as s:
        # 1. Typos: lving → living. Covers the historical 13-row group and
        #    any future sibling typos someone slips in.
        s.query(Listing).filter(Listing.category == 'lving').update(
            {'category': 'living'}, synchronize_session=False)

        # 2. Beauty rows that are tattoo stickers belong under accessories now
        #    that the slug exists. Match on title because "beauty" today is
        #    100% tattoos; if the mix grows this guard stops the rewrite.
        s.query(Listing).filter(
            Listing.category == 'beauty',
            Listing.title.like('%纹身%')
        ).update({'category': 'accessories'}, synchronize_session=False)

        # 3. Earrings sitting under 'other'.
        s.query(Listing).filter(
            Listing.category == 'other',
            (Listing.title.like('%耳%')) | (Listing.title.like('%earring%'))
        ).update({'category': 'accessories'}, synchronize_session=False)

        # 4. Any slug the registry does not know becomes 'other'. Covers junk
        #    like "Height adjustable" or a date string finding its way in.
        valid = set(DEFAULT_CATEGORY_LABELS.keys())
        rows = s.query(Listing).filter(~Listing.category.in_(valid)).all()
        for row in rows:
            row.category = 'other'

        s.commit()


def _migrate_from_json():
    """One-time migration: users.json → User table."""
    users_file = os.path.join(BASE_DIR, '_data', 'users.json')
    if not os.path.exists(users_file):
        return
    with Session() as s:
        if s.query(User).count() > 0:
            return  # already migrated
    with open(users_file, encoding='utf-8') as f:
        data = json.load(f)
    with Session() as s:
        for u in data.values():
            row = User(
                username=u.get('username', ''),
                password=u.get('password', ''),
                role=u.get('role', 'user'),
                email=u.get('email', ''),
                display_name=u.get('display_name', u.get('username', '')),
                is_active=u.get('is_active', True),
                avatar_url=u.get('avatar_url'),
                contact_info=u.get('contact_info'),
            )
            s.add(row)
        s.commit()
    os.rename(users_file, users_file + '.migrated')
    print('✅ Migrated users.json → SQLite')


# ── User helpers ───────────────────────────────────────────────────────────────

def _user_to_dict(u: User) -> dict:
    return {
        'username':        u.username,
        'password':        u.password,
        'role':            u.role,
        'email':           u.email or '',
        'lang':            u.lang,
        'theme':           u.theme,
        'temp_unit':       u.temp_unit,
        'pet_roam':        u.pet_roam,
        'display_name':    u.display_name or u.username,
        'is_active':       u.is_active,
        'suspended_until': u.suspended_until,
        'avatar_url':      u.avatar_url,
        'contact_info':    u.contact_info or '',
        'contact_hidden':  bool(u.contact_hidden),
        'contact_visibility': u.contact_visibility or 'private',
        'address2':        u.address2 or '',
        'wechat':          u.wechat or '',
        'phone':           u.phone or '',
        'address':         u.address or '',
        'postal_code':     u.postal_code or '',
        'fx_qualified':    bool(u.fx_qualified),
        'bio':             u.bio or '',
        'gender':          u.gender or '',
        'birthday':        u.birthday.isoformat() if u.birthday else '',
        'zodiac_visible':  bool(u.zodiac_visible),
        'created_at':      u.created_at.isoformat() if u.created_at else '',
        'terms_accepted':  u.terms_accepted_at is not None,
        'ai_consent':      u.ai_consent_at is not None,
    }


def db_mark_consent(username: str, kind: str) -> bool:
    """Record that a member agreed: `kind` is 'terms' or 'ai'.

    The first time stays: agreeing again does not move the date. False when
    there is no such account."""
    column = {'terms': 'terms_accepted_at', 'ai': 'ai_consent_at'}[kind]
    with Session() as s:
        u = s.query(User).filter_by(username=username).first()
        if not u:
            return False
        if getattr(u, column) is None:
            setattr(u, column, datetime.utcnow())
            s.commit()
        return True


def db_create_user(username: str, password: str, role: str,
                   email: str = '', display_name: str = '') -> dict:
    u = User(username=username, password=password, role=role,
             email=email, display_name=display_name or username)
    with Session() as s:
        s.add(u)
        s.commit()
        s.refresh(u)
        return _user_to_dict(u)


def get_site_theme() -> str:
    """The holiday theme Horizon chose for everyone; 'auto' follows the calendar,
    also when it can't be read: check-session must not fail over a decoration."""
    try:
        with Session() as s:
            row = s.get(SiteSetting, 'site_theme')
            return row.value if row else 'auto'
    except OperationalError:
        return 'auto'


def set_site_theme(theme: str) -> None:
    with Session() as s:
        s.merge(SiteSetting(key='site_theme', value=theme))
        s.commit()


def db_get_user(username: str) -> Optional[dict]:
    with Session() as s:
        u = s.query(User).filter_by(username=username).first()
        return _user_to_dict(u) if u else None


def db_usernames_ci(username: str) -> List[str]:
    """Stored usernames equal to `username` when A-Z / a-z are folded.

    SQLite's lower() folds ASCII only, so the Python side folds the same way
    (Backend/Service/username.ascii_lower). Used by sign-in (the fallback
    after an exact match fails) and by the registration duplicate check.
    """
    from Backend.Service.username import ascii_lower
    with Session() as s:
        rows = s.query(User.username).filter(
            func.lower(User.username) == ascii_lower(username)).all()
        return [r[0] for r in rows]


def db_create_user_if_free(username: str, password: str, role: str,
                           email: str = '', display_name: str = '') -> Optional[dict]:
    """Create the account unless the name is taken in any letter case.

    Returns None when it is taken. The check and the insert share one
    BEGIN IMMEDIATE transaction: user.username is UNIQUE only byte-for-byte,
    so without the writer lock two people registering `Bob` and `bob` at the
    same moment would both get in. The IntegrityError branch is the same
    answer for a writer that got past the check some other way.
    """
    from Backend.Service.username import ascii_lower
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        try:
            taken = s.query(User.id).filter(
                func.lower(User.username) == ascii_lower(username)).first()
            if taken:
                s.rollback()
                return None
            u = User(username=username, password=password, role=role,
                     email=email, display_name=display_name or username)
            s.add(u)
            s.commit()
            s.refresh(u)
            return _user_to_dict(u)
        except IntegrityError:
            s.rollback()
            return None
        except Exception:
            s.rollback()
            raise


def db_display_name(username: str) -> str:
    """Presentation paths must not inherit the legacy user serializer's login fallback."""
    with Session() as s:
        return s.query(User.display_name).filter_by(username=username).scalar() or ''


def db_list_users() -> List[dict]:
    with Session() as s:
        rows = s.query(User).order_by(User.username).all()
        return [_user_to_dict(u) for u in rows]


def db_search_users(q: str) -> List[dict]:
    with Session() as s:
        rows = s.query(User).filter(
            User.username.icontains(q, autoescape=True) |
            User.display_name.icontains(q, autoescape=True)
        ).limit(20).all()
        return [_user_to_dict(u) for u in rows]


def db_update_user(username: str, **fields) -> bool:
    allowed = {'password', 'role', 'email', 'display_name',
               'is_active', 'avatar_url', 'contact_info', 'contact_hidden', 'wechat', 'phone',
               'address', 'address2', 'postal_code', 'fx_qualified', 'bio',
               'gender', 'birthday', 'zodiac_visible'}
    with Session() as s:
        u = s.query(User).filter_by(username=username).first()
        if not u:
            return False
        for key, val in fields.items():
            if key in allowed:
                setattr(u, key, val)
        s.commit()
        return True


def db_delete_user(username: str) -> bool:
    from .cat_puzzle_db import CatClear, CatDaily   # these import this module
    from .gomoku_db import GomokuScore
    from .places_db import PlaceCommentVote
    with Session() as s:
        u = s.query(User).filter_by(username=username).first()
        if not u:
            return False
        s.query(UserSeenMark).filter_by(username=username).delete()
        s.query(Friendship).filter(or_(Friendship.user_a == username, Friendship.user_b == username)).update(
            {'remark_a': None, 'remark_b': None}, synchronize_session=False)
        for game in (GomokuScore, CatClear, CatDaily):   # whoever takes the name next starts at 0
            s.query(game).filter_by(username=username).delete()
        s.query(ListingFavorite).filter_by(username=username).delete()
        s.query(PlaceCommentVote).filter_by(username=username).delete()
        s.delete(u)
        s.commit()
        return True


# ── Activity (last seen) ──────────────────────────────────────────────────────
# Read and written only through these two helpers so the column never rides
# along in _user_to_dict. Callers: Backend/Service/activity.py (write) and
# activity_controller (admin read).

def db_touch_last_seen(username: str, now: datetime, cutoff: datetime) -> int:
    """Set last_seen_at = now unless it was already written after `cutoff`.
    Returns the number of rows changed (0 or 1). The WHERE clause is the
    cross-worker throttle: two processes within the same minute still write
    at most once, whatever their in-memory gates believe.

    Bound as text in the exact layout SQLAlchemy's SQLite DateTime type
    writes ('YYYY-MM-DD HH:MM:SS.ffffff'), so the comparison against rows
    the ORM wrote is a plain string compare and nothing here leans on the
    sqlite3 datetime adapter that Python 3.12 deprecated."""
    fmt = '%Y-%m-%d %H:%M:%S.%f'
    with Session() as s:
        n = s.execute(text(
            'UPDATE user SET last_seen_at = :now WHERE username = :u '
            'AND (last_seen_at IS NULL OR last_seen_at < :cutoff)'
        ), {'now': now.strftime(fmt), 'u': username, 'cutoff': cutoff.strftime(fmt)}).rowcount
        s.commit()
        return n


def db_recent_online(limit: int = 10) -> List[dict]:
    """Most recently seen people, newest first. Only identity and the time."""
    with Session() as s:
        rows = (s.query(User.username, User.display_name, User.last_seen_at)
                 .filter(User.last_seen_at.isnot(None))
                 .order_by(User.last_seen_at.desc())
                 .limit(limit).all())
        return [{
            'username': username,
            'display_name': display_name or username,
            'last_seen_at': seen.isoformat(timespec='seconds') + 'Z',
        } for username, display_name, seen in rows]


CONTACT_FIELDS = {'phone': 50, 'wechat': 200, 'address': 200, 'address2': 200, 'postal_code': 20}
# Settings picked from a fixed list and saved on the account; '' = never chosen.
CHOICE_FIELDS = {'lang': ('en', 'zh'), 'theme': ('light', 'dark', 'system'), 'temp_unit': ('c', 'f'),
                 'pet_roam': ('on', 'off')}


def get_contact_settings(username: str) -> dict:
    with Session() as s:
        u = s.query(User).filter_by(username=username).one()
        viewers = s.query(User).join(ContactVisibilityUser,
            ContactVisibilityUser.viewer_username == User.username).filter(
                ContactVisibilityUser.owner_username == username).order_by(User.username).all()
        visibility = u.contact_visibility or 'private'
        summary = 'Everyone' if visibility == 'public' else 'Only you'
        if visibility == 'selected' and viewers:
            summary = ', '.join(v.display_name or v.username for v in viewers)
        return {
            **{key: getattr(u, key) or '' for key in CONTACT_FIELDS},
            **{key: getattr(u, key) for key in CHOICE_FIELDS},
            'contact_visibility': visibility,
            'allowed': [v.username for v in viewers],
            'audience_summary': summary,
        }


def update_contact_settings(username: str, data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError('Settings must be an object')
    fields = {}
    for key, choices in CHOICE_FIELDS.items():
        if key in data:
            if not isinstance(data[key], str) or data[key] not in ('', *choices):
                raise ValueError(f"{key} must be one of {', '.join(choices)}, or empty (unset)")
            fields[key] = data[key]
    for key, limit in CONTACT_FIELDS.items():
        if key in data:
            if not isinstance(data[key], str) or len(data[key]) > limit:
                raise ValueError(f'{key} must be text of at most {limit} characters')
            fields[key] = data[key].strip()
    visibility = data.get('contact_visibility')
    if 'contact_visibility' in data and visibility not in ('public', 'selected', 'private'):
        raise ValueError('Invalid contact visibility')
    allowed = data.get('allowed')
    if 'allowed' in data:
        if not isinstance(allowed, list) or any(not isinstance(v, str) for v in allowed):
            raise ValueError('allowed must be a list of usernames')
        allowed = set(allowed) - {username}
        friends = set(get_friends(username))
        with Session() as s:
            existing = {u for (u,) in s.query(User.username).filter(User.username.in_(allowed)).all()}
        if not allowed <= friends & existing:
            raise ValueError('Only existing friends can be selected')
    with Session() as s:
        u = s.query(User).filter_by(username=username).one()
        for key, value in fields.items():
            setattr(u, key, value)
        if visibility is not None:
            u.contact_visibility = visibility
        if u.contact_visibility != 'selected' and ('contact_visibility' in data or 'allowed' in data):
            allowed = set()
        if allowed is not None:
            s.query(ContactVisibilityUser).filter_by(owner_username=username).delete()
            s.add_all(ContactVisibilityUser(owner_username=username, viewer_username=v) for v in allowed)
            # Revoked approvals must not prevent a fresh contact request later.
            if u.contact_visibility != 'public':
                revoked = s.query(ContactRequest).filter_by(to_user=username, status='approved')
                if allowed:
                    revoked = revoked.filter(~ContactRequest.from_user.in_(allowed))
                revoked.update({'status': 'declined'}, synchronize_session=False)
        s.commit()
    return get_contact_settings(username)


# ── Session helpers ────────────────────────────────────────────────────────────

def db_create_session(token: str, username: str, expires_at: datetime) -> None:
    sess = UserSession(token=token, username=username, expires_at=expires_at)
    with Session() as s:
        s.add(sess)
        s.commit()


def db_get_session(token: str) -> Optional[dict]:
    with Session() as s:
        sess = s.query(UserSession).filter_by(token=token).first()
        if not sess:
            return None
        return {
            'token':      sess.token,
            'username':   sess.username,
            'expires_at': sess.expires_at,
        }


def db_renew_session(token: str, expires_at: datetime, renew_before: datetime) -> None:
    """Conditional update keeps concurrent workers from renewing twice a day."""
    with Session() as s:
        s.query(UserSession).filter(
            UserSession.token == token,
            UserSession.expires_at < renew_before,
        ).update({'expires_at': expires_at}, synchronize_session=False)
        s.commit()


def db_delete_session(token: str) -> None:
    with Session() as s:
        sess = s.query(UserSession).filter_by(token=token).first()
        if sess:
            s.delete(sess)
            s.commit()


def db_cleanup_sessions() -> None:
    now = datetime.utcnow()
    with Session() as s:
        s.query(UserSession).filter(UserSession.expires_at < now).delete()
        s.commit()


def db_delete_user_sessions(username: str) -> None:
    """Delete all sessions for a user (e.g. after password change)."""
    with Session() as s:
        s.query(UserSession).filter_by(username=username).delete()
        s.commit()


# ── Serialisers ───────────────────────────────────────────────────────────────

def _listing_to_dict(listing: Listing, seller_user: 'User | None' = None) -> dict:
    # Truth lives in the two boolean columns; derive the legacy enum for
    # callers that still read it (older clients, Wanted logic). pickup=1 is
    # the floor if a row somehow has both off, so the UI stays sane.
    pickup   = bool(listing.pickup_available)
    delivery = bool(listing.delivery_available)
    if not pickup and not delivery:
        pickup = True
    if pickup and delivery:
        delivery_type = 'both'
    elif delivery:
        delivery_type = 'delivery'
    else:
        delivery_type = 'pickup'
    return {
        'id':               listing.id,
        'seller_username':  listing.seller_username,
        'seller_display':   ((seller_user.display_name or '') if seller_user else None),
        'seller_avatar':    seller_user.avatar_url if seller_user else None,
        'title':            listing.title,
        'condition':        getattr(listing, 'condition', None) or 'new',
        'description':      listing.description,
        'price':            listing.price,
        'original_price':   listing.original_price,
        'negotiable':       bool(getattr(listing, 'negotiable', False)),
        'agreed_price':     _agreed_offer_price(listing),
        'delivery_type':      delivery_type,
        'pickup_available':   pickup,
        'delivery_available': delivery,
        'delivery_fee':     listing.delivery_fee,
        'category':         listing.category,
        'contact':          listing.contact,
        'status':           listing.status,
        'reserved_for':     getattr(listing, 'reserved_for', None) or None,
        'view_count':       listing.view_count or 0,
        'favorite_count':   listing.favorite_count or 0,
        'click_count':      listing.click_count or 0,
        'created_at':       listing.created_at.isoformat(),
        'updated_at':       listing.updated_at.isoformat(),
        'images':           [{'id': img.id, 'url': img.r2_url, 'order': img.display_order}
                             for img in listing.images],
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _msg_dict(r: Message, viewer=None) -> dict:
    key = getattr(r, 'color_key', None) or DEFAULT_COLOR_KEY
    anonymous = bool(r.is_anonymous)
    if anonymous or key not in COLOR_KEYS:
        key = DEFAULT_COLOR_KEY
    return {
        'id':           r.id,
        'username':     None if anonymous else r.username,
        'display_name': '' if anonymous else r.display_name,
        'is_anonymous': anonymous,
        'is_mine':      viewer == r.username,
        'content':      r.content,
        'created_at':   r.created_at.isoformat(),
        'like_count':   r.like_count or 0,
        'reply_to_id':  r.reply_to_id,
        'thread_id':    r.thread_id,
        'color_key':    key,
        'reply_to':     None,
    }


# Top-level board messages per page. Even on purpose: a desktop lays them out
# in two columns (frontend/src/lib/boardColumns.js). The page reads `per_page`
# from the response, so this is the only place the number is set.
BOARD_PAGE_SIZE = 6


def get_messages(page: int = 1, per_page: int = BOARD_PAGE_SIZE, exclusion=None, viewer=None) -> dict:
    """Return paginated top-level messages with top-2 replies each."""
    offset = (page - 1) * per_page
    with Session() as s:
        base_q = s.query(Message).filter(Message.thread_id == None)
        if exclusion is not None:
            base_q = exclusion.query(base_q, 'message', Message.id, Message.username)
        total  = base_q.count()
        rows   = base_q.order_by(Message.created_at.desc()).offset(offset).limit(per_page).all()
        result = []
        for r in rows:
            replies = s.query(Message).filter_by(thread_id=r.id)
            if exclusion is not None:
                replies = exclusion.query(replies, 'message', Message.id, Message.username)
            reply_count = replies.count()
            top_reps = replies.order_by(Message.like_count.desc(), Message.created_at.asc()).limit(2).all()
            m = _msg_dict(r, viewer)
            m['reply_count'] = reply_count
            m['top_replies'] = []
            for rep in top_reps:
                rd = _msg_dict(rep, viewer)
                if rep.reply_to_id and rep.reply_to_id != r.id:
                    ref = s.query(Message).filter_by(id=rep.reply_to_id).first()
                    if ref and (exclusion is None or exclusion.allows('message', ref.id, ref.username)):
                        rd['reply_to'] = _msg_dict(ref, viewer)
                        rd['reply_to']['content'] = clip_stickers(ref.content, 200)
                m['top_replies'].append(rd)
            result.append(m)
        return {'messages': result, 'total': total, 'page': page, 'per_page': per_page}


def get_replies(thread_id: str, exclusion=None, viewer=None) -> list:
    """Return all replies in a thread, ordered by likes desc then time asc."""
    with Session() as s:
        query = s.query(Message).filter_by(thread_id=thread_id)
        if exclusion is not None:
            parent = s.get(Message, thread_id)
            if not parent or not exclusion.allows('message', parent.id, parent.username):
                return []
            query = exclusion.query(query, 'message', Message.id, Message.username)
        rows = query.order_by(Message.like_count.desc(), Message.created_at.asc()).all()
        result = []
        for r in rows:
            d = _msg_dict(r, viewer)
            if r.reply_to_id and r.reply_to_id != thread_id:
                ref = s.query(Message).filter_by(id=r.reply_to_id).first()
                if ref and (exclusion is None or exclusion.allows('message', ref.id, ref.username)):
                    d['reply_to'] = _msg_dict(ref, viewer)
                    d['reply_to']['content'] = clip_stickers(ref.content, 200)
            result.append(d)
        return result


def count_anonymous_messages_today(username, db=None):
    """Count retained anonymous board posts/replies in the current UTC day."""
    if db is None:
        with Session() as db:
            return count_anonymous_messages_today(username, db)
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    return db.query(Message).filter(
        Message.username == username, Message.is_anonymous.is_(True),
        Message.created_at >= start, Message.created_at < start + timedelta(days=1),
    ).count()


def post_message(username: str, display_name: str, content: str,
                 reply_to_id: str = None, color_key: str = DEFAULT_COLOR_KEY,
                 anonymous: bool = False) -> dict:
    # Silently clamp an unknown key to default — a stale client never errors out
    # on a palette the server has moved on from.
    if anonymous or color_key not in COLOR_KEYS:
        color_key = DEFAULT_COLOR_KEY
    with Session() as s:
        if anonymous:
            # Serialize quota check + insert across workers, not just requests.
            s.execute(text('BEGIN IMMEDIATE'))
            if count_anonymous_messages_today(username, s) >= ANON_DAILY_LIMIT:
                raise AnonymousLimitReached()
        thread_id = None
        if reply_to_id:
            parent = s.query(Message).filter_by(id=reply_to_id).first()
            if parent:
                thread_id = parent.thread_id or parent.id
        msg = Message(
            id=str(uuid.uuid4()),
            username=username,
            display_name=display_name,
            content=content,
            reply_to_id=reply_to_id or None,
            thread_id=thread_id,
            color_key=color_key,
            is_anonymous=anonymous,
        )
        s.add(msg)
        s.commit()
        return _msg_dict(msg, username)


def toggle_like(message_id: str, username: str):
    """Toggle like. Returns {liked, like_count} or None if not found."""
    with Session() as s:
        msg = s.query(Message).filter_by(id=message_id).first()
        if not msg:
            return None
        existing = s.query(MessageLike).filter_by(message_id=message_id, username=username).first()
        if existing:
            s.delete(existing)
            msg.like_count = max(0, (msg.like_count or 0) - 1)
            liked = False
        else:
            s.add(MessageLike(message_id=message_id, username=username))
            msg.like_count = (msg.like_count or 0) + 1
            liked = True
        s.commit()
        return {'liked': liked, 'like_count': msg.like_count}


def get_liked_ids(username: str, message_ids: list) -> set:
    """Return set of message ids (from given list) that username has liked."""
    if not message_ids:
        return set()
    with Session() as s:
        rows = s.query(MessageLike.message_id).filter(
            MessageLike.username == username,
            MessageLike.message_id.in_(message_ids),
        ).all()
        return {r[0] for r in rows}


def delete_message(message_id: str, username: str, is_admin: bool = False) -> bool:
    """Delete a message (and its likes). Users can only delete their own; admins can delete any."""
    with Session() as s:
        row = s.query(Message).filter_by(id=message_id).first()
        if not row:
            return False
        if not is_admin and row.username != username:
            return False
        s.query(MessageLike).filter_by(message_id=message_id).delete()
        s.delete(row)
        s.commit()
        return True


def _enrich_listings(rows: list, s) -> list[dict]:
    """Batch-fetch seller User rows and attach display info + seller rating."""
    usernames = list({r.seller_username for r in rows})
    sellers   = {u.username: u for u in s.query(User).filter(User.username.in_(usernames)).all()}
    out = [_listing_to_dict(r, sellers.get(r.seller_username)) for r in rows]
    if usernames:
        ratings = _batch_rating_summary(usernames, s)
        for d in out:
            r = ratings.get(d['seller_username'])
            if r and r['count'] > 0:
                d['seller_avg_rating']   = r['avg']
                d['seller_rating_count'] = r['count']
    return out


def _batch_rating_summary(usernames: list, s) -> dict:
    """Compute per-user {avg,count} over visible (non-blind) reviews.
    Only looks at reviews where either the counterpart has reviewed too, or
    the review is at least REVIEW_BLIND_DAYS old. One query.
    """
    if not usernames:
        return {}
    now = datetime.now(timezone.utc)
    try:
        rows = s.query(Review).filter(Review.to_user.in_(usernames)).all()
    except Exception:
        return {}
    deal_ids = list({r.deal_id for r in rows})
    counterparts = {}
    deal_map = {}
    if deal_ids:
        for cp in s.query(Review).filter(Review.deal_id.in_(deal_ids)).all():
            counterparts.setdefault(cp.deal_id, []).append(cp)
        for d in s.query(Deal).filter(Deal.id.in_(deal_ids)).all():
            deal_map[d.id] = d
    agg = {}
    for r in rows:
        # Skip reviews on closed deals (seller restored the listing).
        if deal_map.get(r.deal_id) and deal_map[r.deal_id].status == 'closed':
            continue
        cps = [c for c in counterparts.get(r.deal_id, []) if c.id != r.id]
        visible = _review_visible(r, cps[0] if cps else None, now)
        if not visible:
            continue
        row = agg.setdefault(r.to_user, {'total': 0, 'count': 0})
        row['total'] += r.rating
        row['count'] += 1
    return {u: {'avg': round(v['total'] / v['count'], 2), 'count': v['count']}
            for u, v in agg.items()}


# ── Category helpers ─────────────────────────────────────────────────────────

def get_categories(active_only: bool = True) -> list[dict]:
    """Return categories ordered by .order field."""
    with Session() as s:
        q = s.query(Category)
        if active_only:
            q = q.filter_by(active=True)
        rows = q.order_by(Category.order).all()
        return [_category_to_dict(r) for r in rows]


def _category_to_dict(r: Category) -> dict:
    return {'slug': r.slug, 'label': r.label, 'label_zh': r.label_zh or '',
            'order': r.order, 'active': r.active, 'icon': r.icon or 'fa-tag'}


def upsert_category(slug: str, label: str, order: int, active: bool,
                    icon: str = 'fa-tag', label_zh: str = '') -> dict:
    """Create or update a category. Returns the saved dict."""
    slug = slug.strip().lower().replace(' ', '_')
    icon = icon.strip() or 'fa-tag'
    label_zh = (label_zh or '').strip() or None
    with Session() as s:
        row = s.query(Category).filter_by(slug=slug).first()
        if row:
            row.label    = label
            row.label_zh = label_zh
            row.order    = order
            row.active   = active
            row.icon     = icon
        else:
            row = Category(slug=slug, label=label, label_zh=label_zh,
                           order=order, active=active, icon=icon)
            s.add(row)
        s.commit()
        return _category_to_dict(row)


def delete_category(slug: str) -> bool:
    """Delete a category. Returns False if not found."""
    with Session() as s:
        row = s.query(Category).filter_by(slug=slug).first()
        if not row:
            return False
        s.delete(row)
        s.commit()
        return True


def category_slug_valid(slug: str) -> bool:
    """Return True if slug exists (active or inactive) in the categories table."""
    with Session() as s:
        return s.query(Category).filter_by(slug=slug).count() > 0


# ── Listing helpers ───────────────────────────────────────────────────────────

def get_all_listings(status: str = 'active',
                     limit: Optional[int] = None,
                     offset: int = 0, exclusion=None) -> list[dict]:
    """Return listings newest-first, optionally paged.

    `limit=None` keeps the old behaviour (whole table) so legacy callers do
    not change. Browse now passes a small limit so the first paint is cheap
    and the rest of the catalogue arrives in batches as the user scrolls.
    """
    with Session() as s:
        q = s.query(Listing).filter_by(status=status)\
                            .order_by(Listing.created_at.desc())
        if exclusion is not None:
            q = exclusion.query(q, 'listing', Listing.id, Listing.seller_username)
        if limit is not None:
            q = q.offset(max(0, int(offset))).limit(int(limit))
        rows = q.all()
        return _enrich_listings(rows, s)


def count_listings(status: str = 'active', exclusion=None) -> int:
    with Session() as s:
        query = s.query(Listing).filter_by(status=status)
        if exclusion is not None:
            query = exclusion.query(query, 'listing', Listing.id, Listing.seller_username)
        return query.count()


# ── Home rail (Today's picks) ───────────────────────────────────────────
# Three deterministic slots chosen once per (day, seed):
#   hot    — active + has image, highest view_count (ties: newer wins)
#   fresh  — active + has image, newest created_at (not already hot)
#   rotate — active + has image, fewest rail days in last 14, then fewest
#            views, then hash(day + seed + listing_id) as a tie-break
#            (not already hot/fresh)
# Only the rotate slot depends on seed; hot/fresh are stable across seeds.

def _rail_candidates(s) -> list[Listing]:
    """Active listings that have at least one image. `images` is eager-loaded
    (one extra query), so neither this filter nor `_listing_to_dict` reads
    them one listing at a time."""
    rows = (s.query(Listing)
              .options(selectinload(Listing.images))
              .filter(Listing.status == 'active')
              .all())
    return [r for r in rows if r.images]


def _days_on_rail(s, day: str) -> dict:
    """Days each listing spent on the rail (any slot) in the 14 days up to `day`."""
    from datetime import timedelta
    try:
        cutoff_day = (datetime.strptime(day, '%Y-%m-%d') - timedelta(days=13)).strftime('%Y-%m-%d')
    except ValueError:
        cutoff_day = day
    rows = (s.query(RailImpression.listing_id, func.count(func.distinct(RailImpression.day)))
             .filter(RailImpression.day >= cutoff_day)
             .group_by(RailImpression.listing_id)
             .all())
    return {lid: int(c or 0) for lid, c in rows}


def _rotate_key(day: str, seed: int, days_on_rail: dict):
    """The rotate order: fewest rail-days, fewest views, hash tie-break."""
    import hashlib

    def key(r):
        h = hashlib.sha256(f'{day}|{seed}|{r.id}'.encode('utf-8')).hexdigest()
        return (days_on_rail.get(r.id, 0), r.view_count or 0, int(h[:16], 16))
    return key


def rail_deck_rest(day: str, skip_ids, exclusion=None, viewer=None, limit=None) -> list[dict]:
    """The first `limit` rail candidates outside `skip_ids`, not `viewer`'s
    own, in the rotate order of seed 0: what follows the three picks in the
    swipe deck. `slot` is None."""
    with Session() as s:
        rows = [r for r in _rail_candidates(s) if r.id not in skip_ids and r.seller_username != viewer
                and (exclusion is None or exclusion.allows('listing', r.id, r.seller_username))]
        rows.sort(key=_rotate_key(day, 0, _days_on_rail(s, day)))
        return _rail_dicts(s, [(None, r) for r in rows[:limit]])


def pick_rail_items(day: str, seed: int = 0, exclusion=None) -> list[dict]:
    """Return up to three listing dicts tagged with their slot. `day` is the
    local YYYY-MM-DD string the caller computed; keeping that outside the
    model keeps the helper timezone-agnostic and easy to test.
    """
    from datetime import timedelta

    with Session() as s:
        candidates = _rail_candidates(s)
        if exclusion is not None:
            candidates = [r for r in candidates if exclusion.allows('listing', r.id, r.seller_username)]
        if not candidates:
            return []

        days_on_rail = _days_on_rail(s, day)

        # No-repeat windows are per slot (last three days, today included).
        # Counting impressions from every slot here was the bug: with ~19
        # active listings and 3 slots a day, every candidate had been on the
        # rail within 3 days, the exclusion became a no-op and `hot` fell back
        # to raw view_count — the same item for days. A listing that held `hot`
        # recently stays out of `hot`; a listing that held `fresh` recently
        # stays out of `fresh`; one slot's history never shadows the other.
        try:
            recent_cutoff = (datetime.strptime(day, '%Y-%m-%d') - timedelta(days=2)).strftime('%Y-%m-%d')
        except ValueError:
            recent_cutoff = day
        recent_hot_ids = {lid for (lid,) in s.query(RailImpression.listing_id)
                          .filter(RailImpression.day >= recent_cutoff,
                                  RailImpression.slot == 'hot')
                          .distinct().all()}
        recent_fresh_ids = {lid for (lid,) in s.query(RailImpression.listing_id)
                            .filter(RailImpression.day >= recent_cutoff,
                                    RailImpression.slot == 'fresh')
                            .distinct().all()}

        # When a listing last held `fresh`, for the fresh fallback: never-shown
        # first, then the oldest appearance.
        last_fresh = {lid: d for lid, d in
                      s.query(RailImpression.listing_id, func.max(RailImpression.day))
                      .filter(RailImpression.slot == 'fresh')
                      .group_by(RailImpression.listing_id).all()}

        picked: list[tuple[str, Listing]] = []
        used_ids: set[str] = set()

        # hot: skip anything that held `hot` in the last three days, then
        # push listings that have been on the rail often (any slot, last 14
        # days) behind the less-shown ones in tiers of three shelf days, so a
        # popular item with a day or two on the shelf still beats an unseen
        # dud, but one that has been up for a week yields. Views and newness
        # break ties inside a tier.
        hot_sorted = sorted(
            candidates,
            key=lambda r: (
                1 if r.id in recent_hot_ids else 0,
                days_on_rail.get(r.id, 0) // 3,
                -(r.view_count or 0),
                -(r.created_at.timestamp() if r.created_at else 0.0),
            ),
        )
        if hot_sorted:
            picked.append(('hot', hot_sorted[0]))
            used_ids.add(hot_sorted[0].id)

        # fresh: the newest listing from the last 14 days that did not hold
        # `fresh` in the last three days. When none is left, the listing whose
        # last `fresh` appearance is oldest (never shown sorts first), newest
        # on tie. Hot history is deliberately not consulted.
        try:
            fresh_cutoff = (datetime.strptime(day, '%Y-%m-%d') - timedelta(days=13)).date()
        except ValueError:
            fresh_cutoff = None

        remaining = [r for r in candidates if r.id not in used_ids]
        new_enough = [r for r in remaining
                      if fresh_cutoff and r.created_at and r.created_at.date() >= fresh_cutoff
                      and r.id not in recent_fresh_ids]
        if new_enough:
            fresh_pool = new_enough
            fresh_key = lambda r: -(r.created_at.timestamp() if r.created_at else 0.0)
        else:
            fresh_pool = remaining
            fresh_key = lambda r: (
                last_fresh.get(r.id) or '',
                -(r.created_at.timestamp() if r.created_at else 0.0),
            )
        fresh_sorted = sorted(fresh_pool, key=fresh_key)
        if fresh_sorted:
            picked.append(('fresh', fresh_sorted[0]))
            used_ids.add(fresh_sorted[0].id)

        # rotate: fewest rail-days (last 14) → fewest views → hash tie-break.
        remaining = [r for r in candidates if r.id not in used_ids]
        rotate_sorted = sorted(remaining, key=_rotate_key(day, seed, days_on_rail))
        if rotate_sorted:
            picked.append(('rotate', rotate_sorted[0]))
            used_ids.add(rotate_sorted[0].id)

        return _rail_dicts(s, picked)


def _rail_dicts(s, picked: list[tuple[str, Listing]]) -> list[dict]:
    sellers = {u.username: u for u in s.query(User).filter(
        User.username.in_({r.seller_username for _slot, r in picked})
    ).all()}
    out = []
    for slot, row in picked:
        d = _listing_to_dict(row, sellers.get(row.seller_username))
        d['slot'] = slot
        out.append(d)
    return out


def get_rail_items(slots: list[tuple[str, str]]) -> Optional[list[dict]]:
    """Current data for an earlier `pick_rail_items` choice, given as
    (slot, listing_id). None when any of them no longer belongs on the rail
    (gone, not active, or without a photo), so the caller picks again.
    Block / hidden exclusions are the caller's: they are in its cache key.
    """
    if not slots:
        return []
    with Session() as s:
        rows = {r.id: r for r in s.query(Listing).filter(
            Listing.id.in_([lid for _slot, lid in slots]),
            Listing.status == 'active',
        ).all() if r.images}
        if any(lid not in rows for _slot, lid in slots):
            return None
        return _rail_dicts(s, [(slot, rows[lid]) for slot, lid in slots])


def record_rail_impressions(day: str, slot_listing_ids: list[tuple[str, str]]) -> None:
    """Write one row per (listing_id, day, slot). UNIQUE constraint makes the
    second call of the day a no-op per slot. Best-effort — a failure here is
    never allowed to break the rail response.
    """
    if not slot_listing_ids:
        return
    with Session() as s:
        for slot, lid in slot_listing_ids:
            try:
                s.add(RailImpression(listing_id=lid, day=day, slot=slot))
                s.commit()
            except Exception:
                s.rollback()


def count_new_listings_since(since: datetime, exclude_seller: Optional[str] = None, exclusion=None) -> int:
    """Active listings created strictly after `since`, optionally excluding a
    seller (the viewer themselves). Timezone-naive and timezone-aware values
    compare fine against the stored created_at column so callers can pass
    either without an extra conversion step.
    """
    with Session() as s:
        q = s.query(func.count(Listing.id)).filter(
            Listing.status == 'active',
            Listing.created_at > since,
        )
        if exclude_seller:
            q = q.filter(Listing.seller_username != exclude_seller)
        if exclusion is not None:
            q = exclusion.query(q, 'listing', Listing.id, Listing.seller_username)
        return q.scalar() or 0


def get_reserved_listings_for_buyer(username: str) -> list[dict]:
    """Returns an empty list after the trade-intent flow was retired.

    Reserved is now a seller-controlled flag with no attached buyer identity,
    so there is no listing to inject into a particular buyer's Browse view.
    Callers kept for API shape; retire the call sites when touched next.
    """
    return []


def get_listing(listing_id: str) -> Optional[dict]:
    with Session() as s:
        row = s.query(Listing).filter_by(id=listing_id).first()
        if not row:
            return None
        seller = s.query(User).filter_by(username=row.seller_username).first()
        return _listing_to_dict(row, seller)


def increment_view_count(listing_id: str) -> None:
    """Increment view_count for a listing by 1 (best-effort, no error if missing)."""
    with Session() as s:
        row = s.query(Listing).filter_by(id=listing_id).first()
        if row:
            row.view_count = (row.view_count or 0) + 1
            s.commit()


def _click_too_recent(s, listing_id, username, source, ip_hash, now):
    query = s.query(ListingClick.id).filter(ListingClick.listing_id == listing_id)
    if username is not None:
        query = query.filter(ListingClick.username == username,
                             ListingClick.source == source,
                             ListingClick.created_at >= now - timedelta(minutes=10))
    else:
        query = query.filter(ListingClick.username.is_(None),
                             ListingClick.ip_hash == ip_hash,
                             ListingClick.created_at >= now - timedelta(seconds=60))
    return query.first() is not None


def record_click(listing_id, username=None, source='other', ip=''):
    if not isinstance(source, str) or source not in CLICK_SOURCES:
        source = 'other'
    ip_hash = (hashlib.sha1((ip + '|' + listing_id).encode()).hexdigest()[:32]
               if username is None else None)
    with Session() as s:
        # SQLite must serialize the check AND insert, not just the counter update.
        s.execute(text('BEGIN IMMEDIATE'))
        now = datetime.now(timezone.utc)
        listing = s.get(Listing, listing_id)
        if not listing or listing.status not in ('active', 'reserved'):
            return False
        if _click_too_recent(s, listing_id, username, source, ip_hash, now):
            return False
        s.add(ListingClick(listing_id=listing_id, username=username, source=source,
                           ip_hash=ip_hash, created_at=now))
        s.flush()
        s.execute(text('UPDATE listings SET click_count = click_count + 1 WHERE id = :listing_id'),
                  {'listing_id': listing_id})
        s.commit()
        return True


def _get_funnels(s, listings):
    ids = [listing.id for listing in listings]
    if not ids:
        return {}
    impressions = dict(s.query(RailImpression.listing_id, func.count())
                       .filter(RailImpression.listing_id.in_(ids))
                       .group_by(RailImpression.listing_id).all())
    clicks = {lid: (unique, anonymous) for lid, unique, anonymous in
              s.query(ListingClick.listing_id,
                      func.count(func.distinct(ListingClick.username)),
                      func.count() - func.count(ListingClick.username))
              .filter(ListingClick.listing_id.in_(ids))
              .group_by(ListingClick.listing_id).all()}
    # Actual bubbles live in private_chat_messages.sender, with spaced JSON.
    # Parse JSON rather than LIKE so whitespace and malformed chat text are safe.
    payload = func.substr(PrivateChatMessage.content, len('[sys:interest]') + 1)
    contact_listing = func.json_extract(
        case((func.json_valid(payload), payload), else_='{}'), '$.listing_id')
    pair_room = case(
        (PrivateChatMessage.sender < Listing.seller_username,
         PrivateChatMessage.sender + ':' + Listing.seller_username),
        else_=Listing.seller_username + ':' + PrivateChatMessage.sender)
    contacts = dict(s.query(Listing.id, func.count(func.distinct(PrivateChatMessage.sender)))
                    .join(PrivateChatMessage, contact_listing == Listing.id)
                    .filter(Listing.id.in_(ids),
                            PrivateChatMessage.content.startswith('[sys:interest]'),
                            PrivateChatMessage.sender != Listing.seller_username,
                            PrivateChatMessage.room_key == pair_room)
                    .group_by(Listing.id).all())
    funnels = {}
    for listing in listings:
        imp = impressions.get(listing.id, 0)
        count = listing.click_count or 0
        unique, anonymous = clicks.get(listing.id, (0, 0))
        contact = contacts.get(listing.id, 0)
        funnels[listing.id] = {
            'listing_id': listing.id, 'impressions': imp, 'clicks': count,
            'unique_clicks': unique, 'anon_clicks': anonymous, 'contacts': contact,
            'ctr': round(min(count / imp, 1), 3) if imp else 0,
            'contact_rate': round(min(contact / count, 1), 3) if count else 0,
        }
    return funnels


def get_funnel(listing_id):
    with Session() as s:
        listing = s.get(Listing, listing_id)
        return _get_funnels(s, [listing])[listing_id] if listing else None


def get_my_funnels(username):
    with Session() as s:
        listings = s.query(Listing).filter(Listing.seller_username == username,
                                           Listing.status.in_(['active', 'reserved', 'paused', 'sold'])).all()
        return _get_funnels(s, listings)


def get_my_listings(username: str) -> list[dict]:
    with Session() as s:
        rows = s.query(Listing).filter_by(seller_username=username)\
                               .order_by(Listing.created_at.desc()).all()
        _expire_stale_offers(s)
        counts = dict(s.query(ListingOffer.listing_id, func.count(ListingOffer.id)).filter(
            ListingOffer.listing_id.in_([r.id for r in rows]), ListingOffer.status == 'pending',
        ).group_by(ListingOffer.listing_id).all()) if rows else {}
        out = _enrich_listings(rows, s)
        for item in out:
            item['pending_offer_count'] = counts.get(item['id'], 0)
        s.commit()
        return out


# What a seller's public page shows. Paused is the seller parking an item and
# removed is gone; neither belongs on a page a stranger reads. Sold stays so
# the page doubles as a track record, under a Sold mask.
PROFILE_STATUSES = ('active', 'reserved', 'sold')


def get_profile_listings_by_user(username: str) -> list[dict]:
    """Listings for a seller's public page: active and reserved first, sold
    last, newest first within each group. Never paused or removed."""
    with Session() as s:
        rows = s.query(Listing)\
                .filter(Listing.seller_username == username, Listing.status.in_(PROFILE_STATUSES))\
                .order_by(case((Listing.status == 'sold', 1), else_=0), Listing.created_at.desc())\
                .all()
        return _enrich_listings(rows, s)


# ── Favourites ────────────────────────────────────────────────────────────────

def add_favorite(username: str, listing_id: str) -> bool:
    """Idempotent: saving twice keeps the first row and its date. False when
    the listing was deleted meanwhile, so no row outlives it."""
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        if not s.get(Listing, listing_id):
            return False
        if not s.query(ListingFavorite).filter_by(username=username, listing_id=listing_id).first():
            s.add(ListingFavorite(username=username, listing_id=listing_id))
        s.commit()
        return True


def remove_favorite(username: str, listing_id: str) -> None:
    with Session() as s:
        s.query(ListingFavorite).filter_by(username=username, listing_id=listing_id).delete()
        s.commit()


def favorite_ids(username: str) -> set:
    with Session() as s:
        return {lid for (lid,) in s.query(ListingFavorite.listing_id).filter_by(username=username)}


def is_favorite(username: str, listing_id: str) -> bool:
    with Session() as s:
        return s.query(ListingFavorite.id).filter_by(username=username, listing_id=listing_id).first() is not None


def get_favorites(username: str, exclusion=None) -> list[dict]:
    """What `username` saved, newest saved first. Sold stays (PROFILE_STATUSES)
    so a saved item does not vanish silently; paused and removed never show."""
    with Session() as s:
        q = (s.query(Listing).join(ListingFavorite, ListingFavorite.listing_id == Listing.id)
              .filter(ListingFavorite.username == username, Listing.status.in_(PROFILE_STATUSES))
              .order_by(ListingFavorite.created_at.desc(), ListingFavorite.id.desc()))
        if exclusion is not None:
            q = exclusion.query(q, 'listing', Listing.id, Listing.seller_username)
        return _enrich_listings(q.all(), s)


def create_listing(seller: str, title: str, description: str,
                   price: float, category: str, contact: str,
                   original_price: float = None,
                   delivery_type: str = 'pickup',
                   delivery_fee: float = None,
                   pickup_available: bool = None,
                   delivery_available: bool = None,
                   condition: str = 'new', negotiable: bool = False) -> str:
    """Create a listing row and return its id."""
    # Clients may send the booleans directly, the legacy enum, or neither.
    # Normalise so the two booleans are the stored truth and the enum goes
    # along for compatibility.
    if pickup_available is None and delivery_available is None:
        pickup_available   = delivery_type in ('pickup', 'both')
        delivery_available = delivery_type in ('delivery', 'both')
    else:
        pickup_available   = bool(pickup_available)
        delivery_available = bool(delivery_available)
        if not pickup_available and not delivery_available:
            pickup_available = True
        delivery_type = ('both' if pickup_available and delivery_available
                         else 'delivery' if delivery_available
                         else 'pickup')
    if condition not in ('new', 'used_6m', 'used_1y', 'used_1y_plus'):
        condition = 'new'
    listing = Listing(
        id=str(uuid.uuid4()),
        seller_username=seller,
        title=title,
        description=description,
        price=price,
        original_price=original_price,
        negotiable=negotiable,
        delivery_type=delivery_type,
        pickup_available=pickup_available,
        delivery_available=delivery_available,
        delivery_fee=delivery_fee,
        category=category,
        condition=condition,
        contact=contact,
    )
    with Session() as s:
        s.add(listing)
        s.commit()
        return listing.id


def add_image(listing_id: str, r2_url: str, r2_key: str, order: int) -> str:
    """Add an image record linked to a listing. Returns image id."""
    img = ListingImage(
        id=str(uuid.uuid4()),
        listing_id=listing_id,
        r2_url=r2_url,
        r2_key=r2_key,
        display_order=order,
    )
    with Session() as s:
        s.add(img)
        s.commit()
        return img.id


def listing_image_room(listing_id: str, seller: str, max_images: int, allow_any: bool = False) -> Optional[int]:
    """How many more photos `seller`'s listing can take, or None when the
    listing is not theirs. The pre-flight for an append: the caller refuses
    before anything reaches R2."""
    with Session() as s:
        q = s.query(Listing).filter_by(id=listing_id)
        if not allow_any:
            q = q.filter_by(seller_username=seller)
        row = q.first()
        if not row:
            return None
        return max(0, max_images - len(row.images))


def append_listing_images(listing_id: str, seller: str, uploads: list, max_images: int, allow_any: bool = False) -> list:
    """Attach already-uploaded photos to the seller's listing, after any it
    has, in one transaction. `uploads` is [(r2_url, r2_key), ...]. Returns the
    new image ids. Raises LookupError when the listing is not theirs and
    ValueError when the total would pass `max_images` (both re-checked here,
    so two concurrent appends cannot overshoot). The caller deletes the R2
    objects when this raises."""
    with Session() as s:
        q = s.query(Listing).filter_by(id=listing_id)
        if not allow_any:
            q = q.filter_by(seller_username=seller)
        row = q.first()
        if not row:
            raise LookupError(listing_id)
        if len(row.images) + len(uploads) > max_images:
            raise ValueError('too many images')
        start = max((img.display_order for img in row.images), default=-1) + 1
        ids = []
        for i, (r2_url, r2_key) in enumerate(uploads):
            img = ListingImage(id=str(uuid.uuid4()), listing_id=listing_id,
                               r2_url=r2_url, r2_key=r2_key, display_order=start + i)
            s.add(img)
            ids.append(img.id)
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return ids


def remove_listing_image(listing_id: str, image_id: str, seller: str, allow_any: bool = False) -> Optional[str]:
    """Delete one photo row from the seller's listing. Returns its r2_key so
    the caller can drop the object, or None when the listing is not theirs or
    the image is not on it. The listing row itself (id, view_count) is not
    touched beyond updated_at."""
    with Session() as s:
        q = s.query(Listing).filter_by(id=listing_id)
        if not allow_any:
            q = q.filter_by(seller_username=seller)
        row = q.first()
        if not row:
            return None
        img = next((i for i in row.images if i.id == image_id), None)
        if img is None:
            return None
        r2_key = img.r2_key
        s.delete(img)
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return r2_key


def update_listing(listing_id: str, seller: str, allow_any: bool = False, **fields) -> bool:
    """Update allowed text fields. Returns False if not found or wrong seller.
    `allow_any` lets the horizon role edit any listing (moderation)."""
    allowed = {'title', 'description', 'price', 'original_price', 'category', 'condition',
               'contact', 'delivery_type', 'delivery_fee',
               'pickup_available', 'delivery_available', 'negotiable'}
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        q = s.query(Listing).filter_by(id=listing_id)
        if not allow_any:
            q = q.filter_by(seller_username=seller)
        row = q.first()
        if not row:
            return False
        for key, val in fields.items():
            if key in allowed:
                setattr(row, key, val)
        # Whichever side was supplied becomes the truth: boolean pair wins
        # if present, otherwise the enum derives the booleans. Row ends in
        # a consistent state so Browse never shows a half-written listing.
        if 'pickup_available' in fields or 'delivery_available' in fields:
            p = bool(row.pickup_available)
            d = bool(row.delivery_available)
            if not p and not d:
                row.pickup_available = True
                p = True
            row.delivery_type = ('both' if p and d
                                 else 'delivery' if d else 'pickup')
        elif 'delivery_type' in fields:
            dt = row.delivery_type or 'pickup'
            row.pickup_available   = dt in ('pickup', 'both')
            row.delivery_available = dt in ('delivery', 'both')
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return True


def mark_sold(listing_id: str, seller: str) -> bool:
    """Mark an active/reserved listing sold; reject other states or sellers.
    reserved_for is left on the row so the sold card can still say who it
    went to; the deal row is the durable record of the buyer."""
    with Session() as s:
        # Conditional UPDATE makes concurrent/repeated transitions atomic.
        changed = s.query(Listing).filter(
            Listing.id == listing_id, Listing.seller_username == seller,
            Listing.status.in_(('active', 'reserved')),
        ).update({'status': 'sold', 'updated_at': datetime.now(timezone.utc)},
                 synchronize_session=False)
        s.commit()
        return bool(changed)


def restore_listing(listing_id: str, seller: str) -> bool:
    """Restore a sold listing back to active. Returns False if not found or wrong seller."""
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        row = s.query(Listing).filter_by(id=listing_id, seller_username=seller, status='sold').first()
        if not row:
            return False
        row.status       = 'active'
        row.reserved_for = None   # back on the shelf for everyone
        s.query(Deal).filter_by(listing_id=listing_id, status='open').update(
            {'status': 'closed', 'closed_at': datetime.now(timezone.utc)},
            synchronize_session=False)
        row.updated_at   = datetime.now(timezone.utc)
        s.commit()
        return True


def pause_listing(listing_id: str, seller: str) -> bool:
    """Temporarily take an active listing off Browse without selling or
    deleting it (active -> paused). Returns False if not found, wrong
    seller, or not currently active."""
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        row = s.query(Listing).filter_by(id=listing_id, seller_username=seller, status='active').first()
        if not row:
            return False
        row.status     = 'paused'
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return True


def unpause_listing(listing_id: str, seller: str) -> bool:
    """Relist a paused listing (paused -> active). Returns False if not
    found, wrong seller, or not currently paused."""
    with Session() as s:
        row = s.query(Listing).filter_by(id=listing_id, seller_username=seller, status='paused').first()
        if not row:
            return False
        row.status     = 'active'
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return True


def set_listing_status(listing_id: str, status: str,
                       reserved_for: Optional[str] = None) -> Optional[dict]:
    """Set a listing's status directly (reserve / unreserve). Returns the
    refreshed listing dict, or None when the row no longer exists.

    `reserved_for` is stored only when status is 'reserved'; any other
    status clears it so a released or relisted item is never still "held"
    for someone in the data.
    """
    with Session() as s:
        row = s.query(Listing).filter_by(id=listing_id).first()
        if not row:
            return None
        row.status       = status
        row.reserved_for = (reserved_for or None) if status == 'reserved' else None
        row.updated_at   = datetime.now(timezone.utc)
        s.commit()
        s.refresh(row)
        return _listing_to_dict(row)


def delete_listing(listing_id: str, seller: str, allow_any: bool = False) -> Optional[List[str]]:
    """
    Delete a listing and its image records.
    Returns list of r2_keys that must be deleted from R2, or None if not found/permission denied.
    allow_any=True lets an admin delete any listing regardless of seller.
    """
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        if allow_any:
            row = s.query(Listing).filter_by(id=listing_id).first()
        else:
            row = s.query(Listing).filter_by(id=listing_id, seller_username=seller).first()
        if not row:
            return None
        r2_keys = [img.r2_key for img in row.images]
        s.query(ListingFavorite).filter_by(listing_id=listing_id).delete()
        s.delete(row)
        s.commit()
        return r2_keys


# ── Memo helpers ──────────────────────────────────────────────────────────────

def _memo_to_dict(memo: Memo) -> dict:
    return {
        'id':           memo.id,
        'content':      memo.content,
        'type':         memo.type,
        'priority':     memo.priority,
        'status':       memo.status,
        'tags':         json.loads(memo.tags),
        'due_date':     memo.due_date,
        'due_time':     memo.due_time,
        'list_id':      memo.list_id,
        'list_name':    memo.list_name,
        'repeat_kind':     memo.repeat_kind or 'none',
        'repeat_interval': memo.repeat_interval or 1,
        'repeat_days':     parse_days(memo.repeat_days, memo.repeat_kind),
        'completed_at': memo.completed_at.isoformat() if memo.completed_at else None,
        'created_at':   memo.created_at.isoformat(),
        'updated_at':   memo.updated_at.isoformat(),
    }


def get_memos(username: str, status: str = None, memo_type: str = None,
              priority: str = None, view: str = None, list_id: str = None,
              limit: int = 500, offset: int = 0) -> tuple:
    """Return (list_of_dicts, total_count) for the user's memos.

    view: one of {today, tomorrow, week, planned, inbox, completed, grocery}
          — overrides the loose status/priority filters with a fixed cut.
          'grocery' is the shopping list: open memos of type 'grocery', in a
          project or not. The inbox leaves those out, so an item sits in one
          place; the date views keep them, so a dated item still shows up.
    list_id: restrict to memos in that user list (null = "inbox").

    "Today" is the America/Chicago calendar date, matching the frontend's
    local-date labels; the server runs on UTC, where the day flips at 18:00
    or 19:00 Chicago time.
    """
    from datetime import timedelta as _td
    with Session() as s:
        q = s.query(Memo).filter_by(username=username)
        if status:
            q = q.filter_by(status=status)
        if memo_type:
            q = q.filter_by(type=memo_type)
        if priority:
            q = q.filter_by(priority=priority)
        if list_id is not None:
            if list_id == '':
                q = q.filter(Memo.list_id.is_(None))
            else:
                q = q.filter(Memo.list_id == list_id)
        if view:
            ct_today = _chicago_today()
            today = ct_today.isoformat()
            tomorrow = (ct_today + _td(days=1)).isoformat()
            week_end = (ct_today + _td(days=7)).isoformat()
            if view == 'today':
                q = q.filter(Memo.due_date <= today, Memo.status != 'completed')
            elif view == 'tomorrow':
                q = q.filter(Memo.due_date == tomorrow, Memo.status != 'completed')
            elif view == 'week':
                q = q.filter(Memo.due_date.isnot(None),
                             Memo.due_date <= week_end,
                             Memo.status != 'completed')
            elif view == 'planned':
                q = q.filter(Memo.due_date.isnot(None), Memo.status != 'completed')
            elif view == 'completed':
                q = q.filter_by(status='completed')
            elif view == 'inbox':
                q = q.filter(Memo.list_id.is_(None), Memo.status != 'completed',
                             or_(Memo.type.is_(None), Memo.type != 'grocery'))
            elif view == 'grocery':
                q = q.filter(Memo.type == 'grocery', Memo.status != 'completed')
        q = q.order_by(Memo.due_date.asc().nullslast(), Memo.due_time.asc().nullslast(),
                       Memo.created_at.desc())
        total = q.count()
        rows  = q.offset(offset).limit(limit).all()
        return [_memo_to_dict(r) for r in rows], total


def create_memo(username: str, content: str, memo_type: str = 'general',
                priority: str = 'normal', tags: list = None,
                due_date: str = None, list_id: str = None,
                due_time: str = None, repeat_kind: str = 'none',
                repeat_interval: int = 1, repeat_days: str = None) -> str:
    """Insert a memo row and return its id. Repeat fields arrive already
    validated and normalised (Backend.Service.recurrence.normalize_repeat)."""
    list_name = None
    if list_id:
        with Session() as s:
            row = s.query(MemoList).filter_by(id=list_id, username=username).first()
            if row:
                list_name = row.name
            else:
                list_id = None  # unknown list id becomes Inbox rather than a dangling pointer
    memo = Memo(
        id=str(uuid.uuid4()),
        username=username,
        content=content,
        type=memo_type,
        priority=priority,
        tags=json.dumps(tags or []),
        due_date=due_date,
        due_time=due_time,
        list_id=list_id,
        list_name=list_name,
        repeat_kind=repeat_kind or 'none',
        repeat_interval=repeat_interval or 1,
        repeat_days=repeat_days,
    )
    with Session() as s:
        s.add(memo)
        s.commit()
        return memo.id


def get_memo_by_id(memo_id: str, username: str) -> Optional[dict]:
    with Session() as s:
        row = s.query(Memo).filter_by(id=memo_id, username=username).first()
        return _memo_to_dict(row) if row else None


def update_memo(memo_id: str, username: str, **fields) -> bool:
    allowed = {'content', 'type', 'priority', 'tags', 'due_date', 'due_time', 'status', 'list_id',
               'repeat_kind', 'repeat_interval', 'repeat_days'}
    with Session() as s:
        row = s.query(Memo).filter_by(id=memo_id, username=username).first()
        if not row:
            return False
        for key, val in fields.items():
            if key not in allowed:
                continue
            if key == 'tags':
                val = json.dumps(val) if isinstance(val, list) else val
            if key == 'list_id':
                # Resolving list_id also updates the denormalised name.
                if val:
                    lst = s.query(MemoList).filter_by(id=val, username=username).first()
                    if lst:
                        row.list_name = lst.name
                    else:
                        val = None
                        row.list_name = None
                else:
                    row.list_name = None
            setattr(row, key, val)
        if fields.get('status') == 'completed' and row.completed_at is None:
            row.completed_at = datetime.now(timezone.utc)
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return True


# ── MemoList helpers ───────────────────────────────────────────────────

def _list_to_dict(lst: 'MemoList') -> dict:
    return {
        'id':         lst.id,
        'name':       lst.name,
        'color':      lst.color,
        'sort_order': lst.sort_order,
        'created_at': lst.created_at.isoformat() if lst.created_at else None,
    }


def get_memo_lists(username: str) -> list:
    with Session() as s:
        rows = (s.query(MemoList)
                 .filter_by(username=username)
                 .order_by(MemoList.sort_order.asc(), MemoList.created_at.asc())
                 .all())
        return [_list_to_dict(r) for r in rows]


def create_memo_list(username: str, name: str, color: str = '#6b7280') -> dict:
    lst = MemoList(id=str(uuid.uuid4()), username=username, name=name, color=color)
    with Session() as s:
        s.add(lst)
        s.commit()
        return _list_to_dict(lst)


def update_memo_list(list_id: str, username: str, **fields) -> bool:
    allowed = {'name', 'color', 'sort_order'}
    with Session() as s:
        row = s.query(MemoList).filter_by(id=list_id, username=username).first()
        if not row:
            return False
        for key, val in fields.items():
            if key in allowed:
                setattr(row, key, val)
        s.commit()
        # Keep the denormalised list_name on memos in sync.
        if 'name' in fields:
            s.query(Memo).filter_by(username=username, list_id=list_id).update(
                {'list_name': fields['name']}, synchronize_session=False)
            s.commit()
        return True


def delete_memo_list(list_id: str, username: str) -> bool:
    """Deleting a list unassigns its memos (they fall back to Inbox)."""
    with Session() as s:
        row = s.query(MemoList).filter_by(id=list_id, username=username).first()
        if not row:
            return False
        s.query(Memo).filter_by(username=username, list_id=list_id).update(
            {'list_id': None, 'list_name': None}, synchronize_session=False)
        s.delete(row)
        s.commit()
        return True


def complete_memo(memo_id: str, username: str) -> tuple:
    """Mark a memo completed. Returns (found, next_memo_dict_or_None).

    A repeating memo that is still active also gets its next occurrence
    inserted in the same transaction: the completed row stays as history and
    a fresh row copies everything but the due date, which advances by the
    rule (always >= Chicago today). The status flip is a conditional UPDATE
    (... WHERE status != 'completed'); the successor is inserted only when
    that matched one row, so two concurrent or repeated completes of the same
    memo produce exactly one successor.
    """
    with Session() as s:
        row = s.query(Memo).filter_by(id=memo_id, username=username).first()
        if not row:
            return False, None
        if row.status == 'completed':
            return True, None
        now = datetime.now(timezone.utc)
        flipped = (s.query(Memo)
                    .filter(Memo.id == memo_id, Memo.username == username, Memo.status != 'completed')
                    .update({'status': 'completed', 'completed_at': now, 'updated_at': now},
                            synchronize_session=False))
        if flipped != 1:
            # Someone else completed it between our read and the update.
            s.commit()
            return True, None
        nxt = None
        if row.repeat_kind in ('days', 'weekdays', 'months') and row.due_date:
            try:
                due = _date_cls.fromisoformat(str(row.due_date)[:10])
            except ValueError:
                due = None
            if due is not None:
                next_due = advance_due(due, row.repeat_kind, row.repeat_interval or 1,
                                       parse_days(row.repeat_days, row.repeat_kind) or [], _chicago_today())
                nxt = Memo(
                    id=str(uuid.uuid4()),
                    username=row.username,
                    content=row.content,
                    type=row.type,
                    priority=row.priority,
                    status='active',
                    tags=row.tags,
                    due_date=next_due.isoformat(),
                    due_time=row.due_time,
                    list_id=row.list_id,
                    list_name=row.list_name,
                    repeat_kind=row.repeat_kind,
                    repeat_interval=row.repeat_interval,
                    repeat_days=row.repeat_days,
                    created_at=now,
                    updated_at=now,
                )
                s.add(nxt)
        s.commit()
        return True, (_memo_to_dict(nxt) if nxt is not None else None)


def delete_memo(memo_id: str, username: str) -> bool:
    with Session() as s:
        row = s.query(Memo).filter_by(id=memo_id, username=username).first()
        if not row:
            return False
        s.delete(row)
        s.commit()
        return True


def get_memo_statistics(username: str) -> dict:
    with Session() as s:
        rows = s.query(Memo).filter_by(username=username).all()
        status_stats   = {}
        priority_stats = {}
        type_stats     = {}
        for r in rows:
            status_stats[r.status]     = status_stats.get(r.status, 0) + 1
            priority_stats[r.priority] = priority_stats.get(r.priority, 0) + 1
            type_stats[r.type]         = type_stats.get(r.type, 0) + 1
        return {
            'total_memos':    len(rows),
            'status_stats':   status_stats,
            'priority_stats': priority_stats,
            'type_stats':     type_stats,
        }


# ── Group models ───────────────────────────────────────────────────────────────

class Group(Base):
    __tablename__ = 'groups'

    id         = Column(String(36),  primary_key=True, default=lambda: str(uuid.uuid4()))
    name       = Column(String(50),  nullable=False)
    owner      = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime,    nullable=False, default=lambda: datetime.now(timezone.utc))

    description = Column(Text)
    recruit = Column(Text)
    category = Column(String(40))
    cover_url = Column(Text)
    cover_key = Column(Text)
    visibility = Column(String(10), nullable=False, default='public', server_default='public')
    join_policy = Column(String(10), nullable=False, default='request', server_default='request')
    max_members = Column(Integer)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    archived_at = Column(DateTime)


class GroupMember(Base):
    __tablename__ = 'group_members'

    id         = Column(String(36),  primary_key=True, default=lambda: str(uuid.uuid4()))
    group_id   = Column(String(36), ForeignKey('groups.id', ondelete='CASCADE'), nullable=False, index=True)
    username   = Column(String(100), nullable=False, index=True)
    role       = Column(String(20),  nullable=False, default='member')  # owner / member
    joined_at  = Column(DateTime,    nullable=False, default=lambda: datetime.now(timezone.utc))
    last_read_at = Column(DateTime)  # NULL = never opened; unread then counts from joined_at


class GroupMessage(Base):
    __tablename__ = 'group_messages'

    id         = Column(String(36),   primary_key=True, default=lambda: str(uuid.uuid4()))
    group_id   = Column(String(36), ForeignKey('groups.id', ondelete='CASCADE'), nullable=False, index=True)
    sender     = Column(String(100),  nullable=False)
    content    = Column(Text,         nullable=False)
    created_at = Column(DateTime,     nullable=False, default=lambda: datetime.now(timezone.utc))

    kind = Column(String(10), nullable=False, default='text', server_default='text')
    deleted_at = Column(DateTime)
    reply_to_id = Column(String(36))


class GroupJoinRequest(Base):
    __tablename__ = 'group_join_requests'

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    group_id = Column(String(36), ForeignKey('groups.id', ondelete='CASCADE'), nullable=False, index=True)
    username = Column(String(100), nullable=False, index=True)
    message = Column(String(200))
    status = Column(String(10), nullable=False, default='pending')  # 'invited': the owner asked them, they have not joined
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    decided_by = Column(String(100))
    decided_at = Column(DateTime)


# ── Friend / chat models ───────────────────────────────────────────────────────

class FriendRequest(Base):
    __tablename__ = 'friend_requests'

    id         = Column(String(36),  primary_key=True, default=lambda: str(uuid.uuid4()))
    from_user  = Column(String(100), nullable=False, index=True)
    to_user    = Column(String(100), nullable=False, index=True)
    status     = Column(String(20),  nullable=False, default='pending')  # pending/accepted/rejected
    message    = Column(Text,        nullable=True)
    created_at = Column(DateTime,    nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime,    nullable=False,
                        default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc))


FRIEND_REMARK_MAX = 30


class Friendship(Base):
    __tablename__ = 'friendships'

    id         = Column(String(36),  primary_key=True, default=lambda: str(uuid.uuid4()))
    user_a     = Column(String(100), nullable=False, index=True)  # lexicographically smaller
    user_b     = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime,    nullable=False, default=lambda: datetime.now(timezone.utc))
    # What each side calls the other. Private to its writer: read them only
    # through get_friend_remarks. They leave with the row on unfriend.
    remark_a   = Column(String(FRIEND_REMARK_MAX))  # user_a's name for user_b
    remark_b   = Column(String(FRIEND_REMARK_MAX))  # user_b's name for user_a


class PrivateChatMessage(Base):
    __tablename__ = 'private_chat_messages'

    id         = Column(String(36),   primary_key=True, default=lambda: str(uuid.uuid4()))
    room_key   = Column(String(201),  nullable=False, index=True)  # "{user_a}:{user_b}" sorted
    sender     = Column(String(100),  nullable=False)
    content    = Column(Text,         nullable=False)
    created_at = Column(DateTime,     nullable=False, default=lambda: datetime.now(timezone.utc))
    reply_to_id = Column(String(36))
    deleted_at  = Column(DateTime)  # recalled; the text stays for reports, no chat API returns it


class MessageReaction(Base):
    """One person's one reaction to a chat message, private or group."""
    __tablename__ = 'message_reactions'

    message_id = Column(String(36),  primary_key=True)
    username   = Column(String(100), primary_key=True)
    room       = Column(String(201), nullable=False, index=True)  # room_key, or the group's id
    emoji      = Column(String(10),  nullable=False)              # one of REACTIONS
    created_at = Column(DateTime,    nullable=False, default=datetime.utcnow)


class ContactRequest(Base):
    __tablename__ = 'contact_requests'

    id         = Column(Integer,      primary_key=True, autoincrement=True)
    from_user  = Column(String(100),  nullable=False, index=True)
    to_user    = Column(String(100),  nullable=False, index=True)
    status     = Column(String(20),   nullable=False, default='pending')  # pending/approved/declined
    created_at = Column(DateTime,     nullable=False, default=lambda: datetime.now(timezone.utc))


class ChatRead(Base):
    """Tracks the last time each user read each private chat room."""
    __tablename__ = 'chat_read'

    id         = Column(Integer,     primary_key=True, autoincrement=True)
    username   = Column(String(100), nullable=False, index=True)
    room_key   = Column(String(201), nullable=False, index=True)
    read_at    = Column(DateTime,    nullable=False, default=lambda: datetime.utcnow())
    cleared_at = Column(DateTime)  # this user no longer sees what was said up to here; the rows stay


class InviteCode(Base):
    __tablename__ = 'invite_codes'

    id         = Column(Integer,     primary_key=True, autoincrement=True)
    code       = Column(String(100), unique=True, nullable=False)
    valid_from = Column(DateTime,    nullable=False)
    valid_to   = Column(DateTime,    nullable=False)
    created_by = Column(String(100), nullable=False)
    created_at = Column(DateTime,    nullable=False, default=lambda: datetime.now(timezone.utc))


# ── Friend helpers ─────────────────────────────────────────────────────────────

# ── Group helpers ──────────────────────────────────────────────────────────────

class GroupError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# Curated group categories. Free-text categories are rejected so the lobby
# filter and the group card always agree, and the UI can show a localized
# label per language without reading whatever an owner typed in.
GROUP_CATEGORIES = [
    {'slug': 'sports',   'label': 'Sports & Fitness',    'label_zh': '运动健身'},
    {'slug': 'study',    'label': 'Study & Learning',    'label_zh': '学习交流'},
    {'slug': 'music',    'label': 'Music & Arts',        'label_zh': '音乐艺术'},
    {'slug': 'food',     'label': 'Food & Dining',       'label_zh': '美食'},
    {'slug': 'travel',   'label': 'Travel & Outdoors',   'label_zh': '旅行户外'},
    {'slug': 'tech',     'label': 'Tech & Gaming',       'label_zh': '科技游戏'},
    {'slug': 'career',   'label': 'Career & Business',   'label_zh': '职业发展'},
    {'slug': 'local',    'label': 'Local & Community',   'label_zh': '同城生活'},
    {'slug': 'wellness', 'label': 'Health & Wellness',   'label_zh': '健康生活'},
    {'slug': 'other',    'label': 'Other',               'label_zh': '其他'},
]
GROUP_CATEGORY_SLUGS = {c['slug'] for c in GROUP_CATEGORIES}


def validate_group_category(value):
    if not isinstance(value, str):
        raise GroupError('category must be one of the predefined slugs')
    slug = value.strip().lower()
    if slug not in GROUP_CATEGORY_SLUGS:
        raise GroupError('category must be one of the predefined slugs')
    return slug


def _migrate_group_categories():
    """Normalize existing rows against the curated slug list.

    Three-way rewrite: a lowercased slug that is in the list is kept as that
    slug (so legacy 'SPORTS' becomes 'sports' instead of being thrown away);
    anything else, plus NULL, becomes 'other'. Idempotent: a row already on
    the correct slug is left alone. Data is never deleted; the before/after
    counts are logged so an operator can audit the one-off rewrite.
    """
    try:
        with Session() as s:
            legacy = s.query(Group).filter(
                (Group.category.is_(None)) | (~Group.category.in_(GROUP_CATEGORY_SLUGS))
            ).all()
            if not legacy:
                return
            before = {}
            for row in legacy:
                before[row.category] = before.get(row.category, 0) + 1
                normalized = (row.category or '').strip().lower()
                row.category = normalized if normalized in GROUP_CATEGORY_SLUGS else 'other'
            s.commit()
            import logging
            logging.getLogger(__name__).info(
                'Group category migration: rewrote %d rows (prior values: %s)',
                sum(before.values()), before,
            )
    except Exception:
        import logging
        logging.getLogger(__name__).warning('Group category migration failed', exc_info=True)


def validate_group_fields(data, *, creating=False):
    if not isinstance(data, dict):
        raise GroupError('JSON object required')
    fields = {}
    for key, limit in (('name', 50), ('description', 500), ('recruit', 200)):
        if key not in data and not (creating and key == 'name'):
            continue
        value = data.get(key)
        if not isinstance(value, str) or len(value.strip()) > limit or (key == 'name' and not value.strip()):
            raise GroupError(f'{key} must be text (max {limit} characters)')
        fields[key] = value.strip()
    if 'category' in data:
        fields['category'] = validate_group_category(data['category'])
    for key, choices in (('visibility', ('public', 'private')), ('join_policy', ('open', 'request', 'invite'))):
        if key in data:
            if data[key] not in choices:
                raise GroupError(f'Invalid {key}')
            fields[key] = data[key]
    if 'max_members' in data:
        value = data['max_members']
        if value is not None and (type(value) is not int or value < 1 or value > 2147483647):
            raise GroupError('max_members must be a positive integer or null')
        fields['max_members'] = value
    return fields


@contextmanager
def _group_write():
    """Serialize read/check/write on the deployed SQLite DB, across workers."""
    with Session() as s:
        if s.bind.dialect.name == 'sqlite':
            s.execute(text('BEGIN IMMEDIATE'))
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


def _active_group(s, gid):
    g = s.query(Group).filter_by(id=gid, archived_at=None).with_for_update().first()
    if not g:
        raise GroupError('Group not found', 404)
    return g


def _owner_group(s, gid, username):
    g = _active_group(s, gid)
    if g.owner != username:
        raise GroupError('Only the owner can manage this group', 403)
    return g


def _member_count(s, gid):
    return s.query(GroupMember).filter_by(group_id=gid).count()


def _check_group_capacity(s, g):
    if g.max_members is not None and _member_count(s, g.id) >= g.max_members:
        raise GroupError('Group is full', 409)


def _group_to_dict(g):
    return {c.name: (getattr(g, c.name).isoformat() if isinstance(getattr(g, c.name), datetime)
                     else getattr(g, c.name)) for c in Group.__table__.columns}


def _group_card(s, g, username):
    result = _group_to_dict(g)
    result.pop('cover_key', None)
    count = _member_count(s, g.id)
    member = s.query(GroupMember).filter_by(group_id=g.id, username=username).first()
    pending = s.query(GroupJoinRequest).filter_by(group_id=g.id, username=username, status='pending').first()
    result.update(member_count=count, my_status=(
        'member' if member else 'pending' if pending else
        'full' if g.max_members is not None and count >= g.max_members else 'none'))
    if g.owner == username:
        result['pending_requests'] = s.query(GroupJoinRequest).filter_by(group_id=g.id, status='pending').count()
    return result


# Shared with the site, which draws them: the seven by id, then the ones behind the +, stored
# as the character itself. Both are stored: add freely, never rename or drop.
REACTIONS = ()
for _name in ('reactions.json', 'moreReactions.json'):
    with open(os.path.join(BASE_DIR, 'frontend', 'src', 'lib', _name), encoding='utf-8') as _f:
        REACTIONS += tuple(json.load(_f))


def add_message_context(model, room, messages, allows, hidden_users=frozenset()):
    """Give each message dict `reply_to`, the message it answers, and `reactions`.

    `allows(id, sender)` says whether this viewer may see a quoted message. One
    that is recalled, hidden or gone keeps its place with no sender or text.
    """
    reply_ids = {m['reply_to_id'] for m in messages if m['reply_to_id']}
    with Session() as s:
        quoted = {q.id: q for q in s.query(model).filter(model.id.in_(reply_ids))
                  if q.deleted_at is None and allows(q.id, q.sender)} if reply_ids else {}
        reactions = {}
        shown = [m['id'] for m in messages]
        for r in s.query(MessageReaction).filter(MessageReaction.room == room, MessageReaction.message_id.in_(shown)) \
                .order_by(MessageReaction.created_at) if shown else ():
            if r.username not in hidden_users:
                reactions.setdefault(r.message_id, []).append({'username': r.username, 'emoji': r.emoji})
        for m in messages:
            reply_id = m.pop('reply_to_id')
            q = quoted.get(reply_id)
            m['reply_to'] = {'id': reply_id, 'sender': q and q.sender, 'content': q and q.content} if reply_id else None
            m['reactions'] = [] if m['deleted_at'] else reactions.get(m['id'], [])
    return messages


def _set_reaction(s, message_id, room, username, emoji):
    """`emoji` None takes the reaction back; another one replaces it."""
    if emoji:
        s.merge(MessageReaction(message_id=message_id, username=username, room=room, emoji=emoji))
    else:
        s.query(MessageReaction).filter_by(message_id=message_id, username=username).delete()


def _group_msg_to_dict(m):
    return {'id': m.id, 'group_id': m.group_id, 'sender': m.sender,
            'content': m.content if m.deleted_at is None else '', 'kind': m.kind,
            'created_at': m.created_at.isoformat(), 'reply_to_id': m.reply_to_id,
            'deleted_at': m.deleted_at.isoformat() if m.deleted_at else None}


def _group_request_to_dict(r):
    return {c.name: (getattr(r, c.name).isoformat() if isinstance(getattr(r, c.name), datetime)
                     else getattr(r, c.name)) for c in GroupJoinRequest.__table__.columns}


def create_group(name, owner, **settings):
    fields = validate_group_fields(dict(settings, name=name), creating=True)
    with _group_write() as s:
        if s.query(Group).filter_by(owner=owner, archived_at=None).count() >= 5:
            raise GroupError('You can own at most 5 active groups', 409)
        g = Group(id=str(uuid.uuid4()), owner=owner, **fields)
        s.add(g)
        s.add(GroupMember(group_id=g.id, username=owner, role='owner'))
        s.flush()
        return _group_card(s, g, owner)


def _visible_group_texts(s, columns, exclude):
    """What members wrote: no system lines, nothing deleted, nothing hidden from this viewer."""
    query = s.query(*columns).filter(GroupMessage.kind == 'text', GroupMessage.deleted_at.is_(None))
    return exclude.query(query, 'group_message', GroupMessage.id, GroupMessage.sender)


def get_my_groups(username, exclude):
    """The groups a user is in, each with its last message for the chat list."""
    with Session() as s:
        rows = s.query(Group, GroupMember.joined_at).join(GroupMember, GroupMember.group_id == Group.id).filter(
            GroupMember.username == username, Group.archived_at.is_(None)).order_by(Group.created_at.desc()).all()
        mine = aliased(GroupMessage)
        replied = {gid for gid, in _unread_group_texts(s, [GroupMessage.group_id], username, exclude).join(
            mine, mine.id == GroupMessage.reply_to_id).filter(mine.sender == username).distinct()}
        result = []
        for g, joined_at in rows:
            last = _visible_group_texts(s, [GroupMessage], exclude).filter(
                GroupMessage.group_id == g.id).order_by(GroupMessage.created_at.desc(), GroupMessage.id.desc()).first()
            result.append(dict(
                _group_card(s, g, username), last_sender=last.sender if last else None,
                last_content=last.content if last else None, replied_to_me=g.id in replied,
                # A group nobody has written in yet takes the place of the day you joined.
                last_at=_fmt_ct(last.created_at if last else joined_at)))
        return result


def _unread_group_texts(s, columns, username, exclude):
    """Messages from others since this member last had each group open."""
    return _visible_group_texts(s, columns, exclude).join(
        GroupMember, GroupMember.group_id == GroupMessage.group_id).join(
        Group, Group.id == GroupMessage.group_id).filter(
        GroupMember.username == username, GroupMessage.sender != username, Group.archived_at.is_(None),
        GroupMessage.created_at > func.coalesce(GroupMember.last_read_at, GroupMember.joined_at))


def get_group_unread_counts(username, exclude):
    """{group_id: unread messages}, for the groups that have any."""
    with Session() as s:
        rows = _unread_group_texts(s, [GroupMessage.group_id, func.count()], username, exclude).group_by(
            GroupMessage.group_id).all()
        return dict(tuple(r) for r in rows)


def mark_group_read(gid, username):
    with _group_write() as s:
        s.query(GroupMember).filter_by(group_id=gid, username=username).update(
            {'last_read_at': datetime.utcnow()})


def get_group(gid):
    with Session() as s:
        g = s.query(Group).filter_by(id=gid, archived_at=None).first()
        return _group_to_dict(g) if g else None


def get_group_preview(gid, username):
    with Session() as s:
        g = _active_group(s, gid)
        if g.visibility == 'private' and not s.query(GroupMember).filter_by(group_id=gid, username=username).first():
            raise GroupError('Group not found', 404)
        return _group_card(s, g, username)


def get_group_lobby(username, category='', q='', page=1, *, admin=False):
    with Session() as s:
        query = s.query(Group)
        if not admin:
            query = query.filter_by(visibility='public', archived_at=None)
        rows = query.order_by(Group.created_at.desc(), Group.id).all()
        if category:
            rows = [g for g in rows if g.category == category]
        if q:
            rows = [g for g in rows if q.casefold() in ' '.join(
                (g.name, g.description or '', g.recruit or '', g.category or '')).casefold()]
        total = len(rows)
        return {'groups': [_group_card(s, g, username) for g in rows[(page-1)*20:page*20]],
                'categories': [dict(c) for c in GROUP_CATEGORIES],
                'page': page, 'page_size': 20, 'total': total}


def is_group_member(gid, username, role=None):
    with Session() as s:
        q = s.query(GroupMember).filter_by(group_id=gid, username=username)
        if role:
            q = q.filter_by(role=role)
        return q.first() is not None


def get_group_members(gid):
    with Session() as s:
        rows = s.query(GroupMember).filter_by(group_id=gid).order_by(GroupMember.joined_at.asc()).all()
        return [{'username': m.username, 'role': m.role, 'joined_at': m.joined_at.isoformat()} for m in rows]


def _admit_group_member(s, g, username, decided_by):
    """An invite is used up too: someone removed later needs a new one."""
    _check_group_capacity(s, g)
    s.add(GroupMember(group_id=g.id, username=username))
    s.query(GroupJoinRequest).filter(
        GroupJoinRequest.group_id == g.id, GroupJoinRequest.username == username,
        GroupJoinRequest.status.in_(('pending', 'invited'))).update(
        {'status': 'accepted', 'decided_by': decided_by, 'decided_at': datetime.utcnow()})
    s.add(GroupMessage(group_id=g.id, sender=username, content=f'{username} joined the group.', kind='system'))
    g.updated_at = datetime.utcnow()


def add_group_member(gid, username, owner=None):
    with _group_write() as s:
        g = _owner_group(s, gid, owner) if owner else _active_group(s, gid)
        if s.query(GroupMember).filter_by(group_id=gid, username=username).first():
            return False
        _admit_group_member(s, g, username, owner)
        return True


def _is_invited(s, g, username, blocked):
    return g.owner not in blocked and s.query(GroupJoinRequest).filter_by(
        group_id=g.id, username=username, status='invited').first() is not None


def invite_to_group(gid, owner, usernames):
    """Let each of `usernames` in when they say yes. Asking twice is harmless."""
    with _group_write() as s:
        g = _owner_group(s, gid, owner)
        _check_group_capacity(s, g)
        members = {u for u, in s.query(GroupMember.username).filter_by(group_id=gid)}
        for username in set(usernames) - members:
            if not _is_invited(s, g, username, ()):
                s.add(GroupJoinRequest(group_id=gid, username=username, status='invited', decided_by=owner))
        return {'name': g.name, 'members': members}


def get_group_invite(gid, username, blocked=()):
    """The group as an invite card shows it now; None to anyone neither in it nor asked."""
    with Session() as s:
        g = s.query(Group).filter_by(id=gid, archived_at=None).first()
        joined = s.query(GroupMember).filter_by(group_id=gid, username=username).first() is not None
        if not g or not (joined or _is_invited(s, g, username, blocked)):
            return None
        count = _member_count(s, gid)
        return {'joined': joined, 'full': g.max_members is not None and count >= g.max_members,
                'name': g.name, 'cover_url': g.cover_url, 'member_count': count}


def remove_group_member(gid, username):
    with _group_write() as s:
        row = s.query(GroupMember).filter_by(group_id=gid, username=username).first()
        if not row or row.role == 'owner':
            return False
        s.delete(row)
        return True


def update_group_settings(gid, owner, fields):
    fields = validate_group_fields(fields)
    with _group_write() as s:
        g = _owner_group(s, gid, owner)
        if fields.get('max_members') is not None and fields['max_members'] < _member_count(s, gid):
            raise GroupError('max_members cannot be below current membership', 409)
        for key, value in fields.items():
            setattr(g, key, value)
        g.updated_at = datetime.utcnow()
        s.flush()
        return _group_card(s, g, owner)


def set_group_cover(gid, owner, key, url):
    with _group_write() as s:
        g = _owner_group(s, gid, owner)
        old_key = g.cover_key
        g.cover_key, g.cover_url = key, url
        g.updated_at = datetime.utcnow()
        return old_key


def delete_group(gid):
    with _group_write() as s:
        g = s.get(Group, gid)
        if not g:
            return False
        for model in (GroupJoinRequest, GroupMember, GroupMessage):
            s.query(model).filter_by(group_id=gid).delete()
        s.query(MessageReaction).filter_by(room=gid).delete()
        s.delete(g)
        return True


def join_group(gid, username, message='', blocked=()):
    """An invite from the owner opens any group, unless one of the two is in `blocked`."""
    if not isinstance(message, str) or len(message.strip()) > 200:
        raise GroupError('message must be text (max 200 characters)')
    with _group_write() as s:
        g = _active_group(s, gid)
        if s.query(GroupMember).filter_by(group_id=gid, username=username).first():
            return {'my_status': 'member'}
        if _is_invited(s, g, username, blocked):
            _admit_group_member(s, g, username, username)
            return {'my_status': 'member'}
        if g.visibility == 'private':
            raise GroupError('Group not found', 404)
        if g.join_policy == 'invite':
            raise GroupError('This group is invite-only', 403)
        _check_group_capacity(s, g)
        requests = s.query(GroupJoinRequest).filter_by(group_id=gid, username=username)
        if requests.filter_by(status='pending').first():
            raise GroupError('A request is already pending', 409)
        if requests.filter(GroupJoinRequest.status == 'declined',
                           GroupJoinRequest.decided_at > datetime.utcnow() - timedelta(hours=24)).first():
            raise GroupError('Please wait 24 hours after a declined request', 429)
        if g.join_policy == 'open':
            _admit_group_member(s, g, username, username)
            return {'my_status': 'member'}
        r = GroupJoinRequest(group_id=gid, username=username, message=message.strip())
        s.add(r)
        s.flush()
        return {'my_status': 'pending', 'request': _group_request_to_dict(r)}


def withdraw_group_request(gid, username):
    with _group_write() as s:
        _active_group(s, gid)
        r = s.query(GroupJoinRequest).filter_by(group_id=gid, username=username, status='pending').first()
        if not r:
            raise GroupError('Pending request not found', 404)
        r.status, r.decided_by, r.decided_at = 'cancelled', username, datetime.utcnow()


def get_group_requests(gid, owner):
    with Session() as s:
        _owner_group(s, gid, owner)
        return [_group_request_to_dict(r) for r in s.query(GroupJoinRequest).filter_by(
            group_id=gid, status='pending').order_by(GroupJoinRequest.created_at).all()]


def get_owned_group_requests(owner):
    """Everyone waiting to get into any group this user owns, for the one Requests list."""
    with Session() as s:
        rows = s.query(GroupJoinRequest, Group.name).join(Group, Group.id == GroupJoinRequest.group_id).filter(
            Group.owner == owner, Group.archived_at.is_(None),
            GroupJoinRequest.status == 'pending').order_by(GroupJoinRequest.created_at).all()
        return [dict(_group_request_to_dict(r), from_user=r.username, group_name=name) for r, name in rows]


def decide_group_request(gid, rid, owner, action):
    if action not in ('accept', 'decline'):
        raise GroupError('action must be accept or decline')
    with _group_write() as s:
        g = _owner_group(s, gid, owner)
        r = s.query(GroupJoinRequest).filter_by(id=rid, group_id=gid, status='pending').first()
        if not r:
            raise GroupError('Pending request not found', 404)
        if action == 'accept' and not s.query(GroupMember).filter_by(group_id=gid, username=r.username).first():
            _admit_group_member(s, g, r.username, owner)
        r.status = 'accepted' if action == 'accept' else 'declined'
        r.decided_by, r.decided_at = owner, datetime.utcnow()
        s.flush()
        return _group_request_to_dict(r)


def get_group_messages(gid, after=None):
    with Session() as s:
        query = s.query(GroupMessage).filter_by(group_id=gid)
        if after:
            cursor = query.filter_by(id=after).first()
            if not cursor:
                raise GroupError('Invalid message cursor')
            query = query.filter(or_(GroupMessage.created_at > cursor.created_at,
                and_(GroupMessage.created_at == cursor.created_at, GroupMessage.id > cursor.id)))
        return [_group_msg_to_dict(m) for m in query.order_by(GroupMessage.created_at, GroupMessage.id).all()]


def _active_membership(s, gid, username):
    _active_group(s, gid)
    if not s.query(GroupMember).filter_by(group_id=gid, username=username).first():
        raise GroupError('Not a group member', 403)


def post_group_message(gid, sender, content, reply_to=None):
    with _group_write() as s:
        _active_membership(s, gid, sender)
        if reply_to and not s.query(GroupMessage).filter_by(id=reply_to, group_id=gid, kind='text').first():
            raise GroupError('Message not found', 404)
        m = GroupMessage(group_id=gid, sender=sender, content=content.strip(), reply_to_id=reply_to)
        s.add(m)
        s.flush()
        return _group_msg_to_dict(m)


def react_to_group_message(gid, mid, username, emoji, exclude):
    """Only to a message this member can see: not a hidden one or a blocked person's."""
    with _group_write() as s:
        _active_membership(s, gid, username)
        m = s.query(GroupMessage).filter_by(id=mid, group_id=gid, kind='text', deleted_at=None).first()
        if not m or not exclude.allows('group_message', m.id, m.sender):
            raise GroupError('Message not found', 404)
        _set_reaction(s, mid, gid, username, emoji)


def delete_group_message(gid, mid, username, *, admin=False):
    with _group_write() as s:
        g = _active_group(s, gid)
        member = s.query(GroupMember).filter_by(group_id=gid, username=username).first()
        if not member and not admin:
            raise GroupError('Group not found' if g.visibility == 'private' else 'Not a group member',
                             404 if g.visibility == 'private' else 403)
        m = s.query(GroupMessage).filter_by(id=mid, group_id=gid).first()
        if not m:
            raise GroupError('Message not found', 404)
        if not admin and username != g.owner and (m.sender != username or m.kind == 'system'):
            raise GroupError('Only the sender, owner or admin can delete this message', 403)
        m.deleted_at = m.deleted_at or datetime.utcnow()


def archive_group(gid, username, *, admin=False):
    with _group_write() as s:
        g = _active_group(s, gid) if admin else _owner_group(s, gid, username)
        g.archived_at = g.updated_at = datetime.utcnow()


def _friend_pair(a: str, b: str) -> tuple:
    """Return (user_a, user_b) with user_a <= user_b for consistent storage."""
    return (a, b) if a <= b else (b, a)


def _req_to_dict(r: FriendRequest) -> dict:
    return {
        'id':         r.id,
        'from_user':  r.from_user,
        'to_user':    r.to_user,
        'status':     r.status,
        'message':    r.message,
        'created_at': r.created_at.isoformat(),
    }


def send_friend_request(from_user: str, to_user: str, message: str = None) -> Optional[dict]:
    """Create a pending request. Returns None if duplicate pending or already friends."""
    with Session() as s:
        existing = s.query(FriendRequest).filter(
            FriendRequest.status == 'pending',
            ((FriendRequest.from_user == from_user) & (FriendRequest.to_user == to_user)) |
            ((FriendRequest.from_user == to_user)   & (FriendRequest.to_user == from_user))
        ).first()
        if existing:
            return None
        ua, ub = _friend_pair(from_user, to_user)
        if s.query(Friendship).filter_by(user_a=ua, user_b=ub).first():
            return None
        req = FriendRequest(id=str(uuid.uuid4()), from_user=from_user, to_user=to_user, message=message)
        s.add(req)
        s.commit()
        return _req_to_dict(req)


def respond_friend_request(request_id: str, to_user: str, accept: bool) -> bool:
    """Accept or reject. On accept inserts a Friendship row. Returns False if not found."""
    with Session() as s:
        req = s.query(FriendRequest).filter_by(id=request_id, to_user=to_user, status='pending').first()
        if not req:
            return False
        req.status     = 'accepted' if accept else 'rejected'
        req.updated_at = datetime.now(timezone.utc)
        if accept:
            ua, ub = _friend_pair(req.from_user, req.to_user)
            s.add(Friendship(id=str(uuid.uuid4()), user_a=ua, user_b=ub))
        s.commit()
        return True


def get_pending_requests(username: str) -> list:
    with Session() as s:
        rows = s.query(FriendRequest).filter_by(to_user=username, status='pending') \
                                     .order_by(FriendRequest.created_at.desc()).all()
        return [_req_to_dict(r) for r in rows]


def get_sent_requests(username: str) -> list:
    with Session() as s:
        rows = s.query(FriendRequest).filter_by(from_user=username) \
                                     .order_by(FriendRequest.created_at.desc()).all()
        return [_req_to_dict(r) for r in rows]


def identities(usernames) -> dict:
    """{username: what others see of them}. Never the login in place of a blank name."""
    if not usernames:
        return {}
    with Session() as s:
        return {r.username: {'username': r.username, 'display_name': (r.display_name or '').strip() or 'Member',
                             'avatar_url': r.avatar_url}
                for r in s.query(User.username, User.display_name, User.avatar_url).filter(User.username.in_(usernames))}


def get_friends(username: str) -> list:
    with Session() as s:
        rows = s.query(Friendship).filter(
            (Friendship.user_a == username) | (Friendship.user_b == username)
        ).all()
        return [r.user_b if r.user_a == username else r.user_a for r in rows]


def get_friend_remarks(owner: str) -> dict:
    """{friend: remark} as `owner` wrote them. Only `owner` may ever see it."""
    with Session() as s:
        rows = s.query(Friendship).filter(or_(Friendship.user_a == owner, Friendship.user_b == owner)).all()
        both = [(r.user_b, r.remark_a) if r.user_a == owner else (r.user_a, r.remark_b) for r in rows]
        return {friend: remark for friend, remark in both if remark}


def set_friend_remark(owner: str, friend: str, remark: str) -> bool:
    """Write or clear (`''`) what `owner` calls `friend`. False if not friends."""
    ua, ub = _friend_pair(owner, friend)
    with Session() as s:
        n = s.query(Friendship).filter_by(user_a=ua, user_b=ub).update(
            {'remark_a' if owner == ua else 'remark_b': remark or None})
        s.commit()
        return n > 0


def get_friend_suggestions(username: str, limit: int = 10) -> list:
    """Two-hop candidates; only public identity and a distinct mutual count.

    Friendships are stored once per unordered pair. Normalize both directions
    in SQL, and exclude pending requests in either direction before limiting.
    """
    edges = union_all(
        select(Friendship.user_a.label('owner'), Friendship.user_b.label('peer')),
        select(Friendship.user_b.label('owner'), Friendship.user_a.label('peer')),
    ).subquery()
    mine = select(edges.c.peer).where(edges.c.owner == username)
    requested = select(case(
        (FriendRequest.from_user == username, FriendRequest.to_user),
        else_=FriendRequest.from_user,
    )).where(
        FriendRequest.status == 'pending',
        or_(FriendRequest.from_user == username, FriendRequest.to_user == username),
    )
    mutual_count = func.count(func.distinct(edges.c.owner))
    with Session() as s:
        rows = s.query(User.username, User.display_name, User.avatar_url,
                       mutual_count.label('mutual_count')).join(
            edges, edges.c.peer == User.username,
        ).filter(
            edges.c.owner.in_(mine), User.username != username,
            ~User.username.in_(mine), ~User.username.in_(requested),
            User.is_active.is_(True),
        ).group_by(User.username, User.display_name, User.avatar_url).order_by(
            mutual_count.desc(), User.username.asc(),
        ).limit(max(1, min(limit, 10))).all()
        return [{'username': r.username, 'display_name': r.display_name or r.username,
                 'avatar_url': r.avatar_url, 'mutual_count': r.mutual_count} for r in rows]


def are_friends(a: str, b: str) -> bool:
    ua, ub = _friend_pair(a, b)
    with Session() as s:
        return s.query(Friendship).filter_by(user_a=ua, user_b=ub).first() is not None


def remove_friend(a: str, b: str) -> bool:
    ua, ub = _friend_pair(a, b)
    with Session() as s:
        row = s.query(Friendship).filter_by(user_a=ua, user_b=ub).first()
        if not row:
            return False
        s.delete(row)
        s.query(ContactVisibilityUser).filter(or_(
            and_(ContactVisibilityUser.owner_username == a, ContactVisibilityUser.viewer_username == b),
            and_(ContactVisibilityUser.owner_username == b, ContactVisibilityUser.viewer_username == a),
        )).delete(synchronize_session=False)
        s.query(ContactRequest).filter(or_(
            and_(ContactRequest.from_user == a, ContactRequest.to_user == b),
            and_(ContactRequest.from_user == b, ContactRequest.to_user == a),
        ), ContactRequest.status.in_(['pending', 'approved'])).update({'status': 'declined'}, synchronize_session=False)
        s.commit()
        return True


# ── Trade intent helpers (意向成单流) ───────────────────────────────────────

def listing_status(listing_id: str) -> Optional[str]:
    """Return current status of a listing, or None if it doesn't exist."""
    with Session() as s:
        row = s.query(Listing).filter_by(id=listing_id).first()
        return row.status if row else None


# America/Chicago timezone helper (uses zoneinfo — Python 3.9+ built-in)
_CT_TZ = zoneinfo.ZoneInfo('America/Chicago')


def _utc_now() -> datetime:
    """Current UTC time; a seam so tests can pin the clock."""
    return datetime.now(timezone.utc)


def _chicago_today():
    """Today's calendar date in America/Chicago (what the memo views call today)."""
    return _utc_now().astimezone(_CT_TZ).date()

def _fmt_ct(dt: datetime) -> str:
    """Return an ISO-8601 str with America/Chicago offset.
    Handles both timezone-aware and naive datetimes (treats naive as UTC)."""
    if dt.tzinfo is None:
        # Legacy data stored as naive UTC
        dt = dt.replace(tzinfo=timezone.utc)
    ct = dt.astimezone(_CT_TZ)
    return ct.isoformat()


def get_chat_history(a: str, b: str, limit: int = 50,
                     before_id: Optional[str] = None, hidden=None) -> dict:
    """Return a page of messages between two users as `a` sees them, oldest-first.

    The chat opens with the newest `limit` messages. Scrolling to the top
    passes the oldest id back as `before_id` to pull the previous page. The
    cursor is (created_at, id) so two messages written in the same tick still
    page in a stable order. Caller clamps `limit` to 1..200.
    """
    ua, ub   = _friend_pair(a, b)
    room_key = f'{ua}:{ub}'
    limit    = max(1, min(int(limit), 200))
    with Session() as s:
        q = s.query(PrivateChatMessage).filter_by(room_key=room_key)
        if hidden:
            q = q.filter(~PrivateChatMessage.id.in_(hidden))
        cleared = s.query(func.max(ChatRead.cleared_at)).filter_by(username=a, room_key=room_key).scalar()
        if cleared:
            q = q.filter(PrivateChatMessage.created_at > cleared)
        if before_id:
            anchor = s.query(PrivateChatMessage.created_at, PrivateChatMessage.id)\
                       .filter_by(id=before_id).first()
            if anchor:
                a_ts, a_id = anchor
                # Strictly older than the anchor: earlier timestamp, or same
                # timestamp with a smaller id. Ties on both are impossible
                # (id is a uuid primary key) but the <= path stays correct.
                q = q.filter(or_(
                    PrivateChatMessage.created_at < a_ts,
                    and_(PrivateChatMessage.created_at == a_ts,
                         PrivateChatMessage.id < a_id),
                ))
        rows = q.order_by(PrivateChatMessage.created_at.desc(),
                          PrivateChatMessage.id.desc()).limit(limit + 1).all()
        has_more = len(rows) > limit
        rows = rows[:limit]
        rows.reverse()
        return {
            'messages': _chat_msgs_to_dicts(room_key, rows, hidden),
            'has_more': has_more,
        }


def _chat_msgs_to_dicts(room_key, rows, hidden=None):
    """Private messages of one room as its two members see them; `hidden` holds ids a moderator hid."""
    messages = [{'id': r.id, 'room_key': r.room_key, 'sender': r.sender,
                 'content': r.content if r.deleted_at is None else '', 'created_at': _fmt_ct(r.created_at),
                 'deleted_at': r.deleted_at and _fmt_ct(r.deleted_at), 'reply_to_id': r.reply_to_id} for r in rows]
    return add_message_context(PrivateChatMessage, room_key, messages, lambda mid, _: mid not in (hidden or ()))


def save_chat_message(room_key: str, sender: str, content: str, reply_to=None, hidden=None) -> dict:
    """`reply_to` is the id of the message this one answers; one from another room is dropped."""
    with Session() as s:
        if reply_to and not s.query(PrivateChatMessage).filter_by(id=reply_to, room_key=room_key).first():
            reply_to = None
        msg = PrivateChatMessage(id=str(uuid.uuid4()), room_key=room_key, sender=sender,
                                 content=content, reply_to_id=reply_to)
        s.add(msg)
        s.commit()
        s.refresh(msg)
        return _chat_msgs_to_dicts(room_key, [msg], hidden)[0]


def update_chat_message(message_id, username, exclude, *, recall=False, emoji=None):
    """Recall a message, or set `username`'s reaction to it (None takes it back).

    Returns the message as the chat now shows it, or None when there is no such
    message for them: another room's, hidden, already recalled or, for a recall,
    not their own words. Cards the server wrote cannot be recalled, and a
    blocked pair cannot react to each other.
    """
    hidden = exclude.hidden['private_message']
    with _group_write() as s:
        m = s.get(PrivateChatMessage, message_id)
        if not m or m.deleted_at or m.id in hidden or username not in m.room_key.split(':'):
            return None
        if recall:
            if m.sender != username or m.content.startswith('[sys:'):
                return None
            m.deleted_at = datetime.utcnow()
        elif exclude.users.intersection(m.room_key.split(':')):
            return None
        else:
            _set_reaction(s, m.id, m.room_key, username, emoji)
        s.flush()
        s.expunge(m)
    return _chat_msgs_to_dicts(m.room_key, [m], hidden)[0]


# ── Contact request helpers ────────────────────────────────────────────────────

def _contact_req_to_dict(r: ContactRequest) -> dict:
    return {
        'id':         r.id,
        'from_user':  r.from_user,
        'to_user':    r.to_user,
        'status':     r.status,
        'created_at': r.created_at.isoformat(),
    }


def send_contact_request(from_user: str, to_user: str) -> Optional[dict]:
    """Create a pending request; legacy approvals cannot override visibility."""
    can_read = has_contact_access(from_user, to_user)
    with Session() as s:
        if not can_read:
            s.query(ContactRequest).filter_by(from_user=from_user, to_user=to_user,
                status='approved').update({'status': 'declined'})
        existing = s.query(ContactRequest).filter_by(
            from_user=from_user, to_user=to_user
        ).filter(ContactRequest.status.in_(['pending', 'approved'])).first()
        if existing:
            return None
        req = ContactRequest(from_user=from_user, to_user=to_user)
        s.add(req)
        s.commit()
        s.refresh(req)
        return _contact_req_to_dict(req)


def get_contact_requests_received(username: str) -> list:
    """Pending contact requests where I am the target."""
    with Session() as s:
        rows = s.query(ContactRequest).filter_by(to_user=username, status='pending') \
                                      .order_by(ContactRequest.created_at.desc()).all()
        return [_contact_req_to_dict(r) for r in rows]


def get_contact_requests_sent(username: str) -> list:
    """All contact requests I have sent (any status)."""
    with Session() as s:
        rows = s.query(ContactRequest).filter_by(from_user=username) \
                                      .order_by(ContactRequest.created_at.desc()).all()
        return [_contact_req_to_dict(r) for r in rows]


def respond_contact_request(req_id: int, to_user: str, accept: bool) -> Optional[str]:
    """Answer a pending contact request.

    Returns the requester's username so the caller can push the outcome to
    them, or None when there was no pending request to answer. Callers that
    only need success can keep testing the result for truthiness.
    """
    with Session() as s:
        req = s.query(ContactRequest).filter_by(id=req_id, to_user=to_user, status='pending').first()
        if not req:
            return None
        if accept:
            ua, ub = _friend_pair(req.from_user, to_user)
            owner = s.query(User).filter_by(username=to_user).first()
            if not owner or not s.query(Friendship).filter_by(user_a=ua, user_b=ub).first():
                return None
            if owner.contact_visibility == 'private':
                owner.contact_visibility = 'selected'
            if not s.query(ContactVisibilityUser).filter_by(owner_username=to_user, viewer_username=req.from_user).first():
                s.add(ContactVisibilityUser(owner_username=to_user, viewer_username=req.from_user))
        req.status = 'approved' if accept else 'declined'
        requester = req.from_user
        s.commit()
        return requester


def has_contact_access(from_user: str, to_user: str) -> bool:
    """Single visibility gate for both public profiles and the Friends API."""
    with Session() as s:
        owner = s.query(User).filter_by(username=to_user).first()
        if not owner:
            return False
        if from_user == to_user or owner.contact_visibility == 'public':
            return True
        return bool(from_user and owner.contact_visibility == 'selected' and
            s.query(ContactVisibilityUser).filter_by(
                owner_username=to_user, viewer_username=from_user).first())


def get_contact_requests_approved(username: str) -> list:
    """Approved contact requests where I am the target (people I've shared my contact with)."""
    with Session() as s:
        rows = s.query(ContactRequest).filter_by(to_user=username, status='approved') \
                                      .order_by(ContactRequest.created_at.desc()).all()
        return [_contact_req_to_dict(r) for r in rows if has_contact_access(r.from_user, username)]


def revoke_contact_access(req_id: int, to_user: str) -> bool:
    """Revoke an approved contact request (set status back to declined)."""
    with Session() as s:
        req = s.query(ContactRequest).filter_by(id=req_id, to_user=to_user, status='approved').first()
        if not req:
            return False
        owner = s.query(User).filter_by(username=to_user).one()
        if owner.contact_visibility == 'public':
            raise ValueError('Contact is public. Change visibility in Settings before revoking access.')
        req.status = 'declined'
        s.query(ContactVisibilityUser).filter_by(owner_username=to_user, viewer_username=req.from_user).delete()
        s.commit()
        return True


# ── Contact cards ──────────────────────────────────────────────────────────────
# A phone number or address never travels through the chat as typed text.
# What lands in the room is a server-authored `[sys:contact]` card built here
# from the owner's *stored* profile, so the card can only ever say what the
# owner's own profile says — never what a client claims. chat_send refuses
# the `[sys:` prefix from clients; this module and friends_socket are the only
# writers.

# The "+" menu has one share — "Share my contact" — which sends everything
# the profile has in a single card (scope `all`, the default). The narrower
# `contact` (ways to reach me) and `address` (where I live) scopes stay valid
# for callers that want to send one without the other.
CONTACT_CARD_SCOPES = {
    'all':     ('phone', 'wechat', 'address', 'address2', 'postal_code'),
    'contact': ('phone', 'wechat'),
    'address': ('address', 'address2', 'postal_code'),
}
DEFAULT_CONTACT_CARD_SCOPE = 'all'


def build_contact_card(owner: str, fields=None, request_id: Optional[int] = None) -> dict:
    """Payload for a `[sys:contact]` card: the owner's non-empty contact fields.

    `fields` narrows the card to a subset of CONTACT_FIELDS (default: all of
    them, which is what an approved contact request reveals — the same set
    the /contact endpoint returns). Unknown names raise rather than being
    skipped, so a typo can never silently widen or narrow a share. Empty
    values are dropped; the caller decides whether a card with nothing in it
    is still worth sending (an approval is — the requester learns the answer).
    """
    u = db_get_user(owner)
    if not u:
        raise ValueError('User not found')
    wanted = tuple(CONTACT_FIELDS) if fields is None else tuple(fields)
    unknown = set(wanted) - set(CONTACT_FIELDS)
    if unknown:
        raise ValueError('Unknown contact field: ' + ', '.join(sorted(unknown)))
    payload = {
        'owner':      owner,
        'owner_name': u.get('display_name') or owner,
        'fields':     {key: u[key].strip() for key in CONTACT_FIELDS
                       if key in wanted and (u.get(key) or '').strip()},
    }
    if request_id is not None:
        payload['request_id'] = request_id
    return payload


# ── Chat read / unread helpers ─────────────────────────────────────────────────

def mark_chat_read(username: str, room_key: str) -> None:
    """Upsert the last-read timestamp for this user+room."""
    with Session() as s:
        row = s.query(ChatRead).filter_by(username=username, room_key=room_key).first()
        if row:
            row.read_at = datetime.utcnow()
        else:
            s.add(ChatRead(username=username, room_key=room_key))
        s.commit()


def clear_chats(username: str, room_key: Optional[str] = None) -> None:
    """Hide every message so far from this user, in one room or in all of theirs.

    Only their own view changes: the other side keeps the chat, and the rows
    stay for reports. The next message brings the room back.
    """
    with Session() as s:
        now = datetime.utcnow()
        for key in [room_key] if room_key else _dm_rooms(s, username):
            row = s.query(ChatRead).filter_by(username=username, room_key=key).first()
            if not row:
                row = ChatRead(username=username, room_key=key)
                s.add(row)
            row.read_at = row.cleared_at = now
        s.commit()


def _dm_rooms(s, username: str) -> list:
    """The key of every private room this user is in."""
    keys = s.query(PrivateChatMessage.room_key).filter(or_(
        PrivateChatMessage.room_key.startswith(f'{username}:', autoescape=True),
        PrivateChatMessage.room_key.endswith(f':{username}', autoescape=True),
    )).distinct()
    return [key for key, in keys]


def get_unread_counts(username: str, hidden=None) -> dict:
    """Return {other_username: unread_count} for ALL DM rooms (friends and non-friends)."""
    with Session() as s:
        result = {}
        for room_key in _dm_rooms(s, username):
            user_a, user_b = room_key.split(':', 1)
            other     = user_b if user_a == username else user_a
            read_row  = s.query(ChatRead).filter_by(username=username, room_key=room_key).first()
            last_read = read_row.read_at if read_row else datetime(1970, 1, 1)
            unread = s.query(func.count(PrivateChatMessage.id)).filter(
                PrivateChatMessage.room_key == room_key,
                PrivateChatMessage.sender   == other,
                PrivateChatMessage.created_at > last_read,
                PrivateChatMessage.deleted_at.is_(None),
            )
            if hidden:
                unread = unread.filter(~PrivateChatMessage.id.in_(hidden))
            count = unread.scalar() or 0
            if count > 0:
                result[other] = count
        return result


def get_conversations(username: str, hidden=None) -> list:
    """Every DM room this user is in — friends and non-friends alike — with
    the last message and the unread count, newest first.

    This is what the Chats list is drawn from. A non-friend who wrote via
    Market's Reach Out has a room here like anyone else; before 2026-09-21
    such a message raised the badge but had no row anywhere to open it from.
    """
    with Session() as s:
        out = []
        for room_key in _dm_rooms(s, username):
            user_a, user_b = room_key.split(':', 1)
            other = user_b if user_a == username else user_a
            read_row  = s.query(ChatRead).filter_by(username=username, room_key=room_key).first()
            messages = s.query(PrivateChatMessage).filter_by(room_key=room_key)
            if read_row and read_row.cleared_at:
                messages = messages.filter(PrivateChatMessage.created_at > read_row.cleared_at)
            visible = messages.filter(PrivateChatMessage.deleted_at.is_(None))
            if hidden:
                visible = visible.filter(~PrivateChatMessage.id.in_(hidden))
            last = visible.order_by(PrivateChatMessage.created_at.desc()).first()
            # Keep the room even when its only message was hidden or recalled.
            hidden_room = last is None
            if hidden_room:
                last = messages.order_by(PrivateChatMessage.created_at.desc()).first()
            if last is None:
                continue
            last_read = read_row.read_at if read_row else datetime(1970, 1, 1)
            unread = visible.filter(PrivateChatMessage.sender == other,
                                    PrivateChatMessage.created_at > last_read).count()
            out.append({
                'username':     other,
                'last_sender':  last.sender,
                'last_content': '' if hidden_room else last.content,
                'last_at':      _fmt_ct(last.created_at),
                # Rows written before the tz-aware default are naive UTC; make them comparable.
                '_sort':        last.created_at if last.created_at.tzinfo else last.created_at.replace(tzinfo=timezone.utc),
                'unread':       unread,
            })
        out.sort(key=lambda c: c['_sort'], reverse=True)
        for c in out:
            del c['_sort']
        return out


# ── Invite code helpers ────────────────────────────────────────────────────────

def _invite_code_to_dict(r: InviteCode) -> dict:
    return {
        'id':         r.id,
        'code':       r.code,
        'valid_from': r.valid_from.strftime('%Y-%m-%d'),
        'valid_to':   r.valid_to.strftime('%Y-%m-%d'),
        'created_by': r.created_by,
        'created_at': r.created_at.isoformat(),
    }


def create_invite_code(code: str, valid_from: datetime, valid_to: datetime, created_by: str) -> Optional[dict]:
    with Session() as s:
        if s.query(InviteCode).filter_by(code=code).first():
            return None  # duplicate code
        row = InviteCode(code=code, valid_from=valid_from, valid_to=valid_to, created_by=created_by)
        s.add(row)
        s.commit()
        s.refresh(row)
        return _invite_code_to_dict(row)


def get_invite_codes() -> list:
    with Session() as s:
        rows = s.query(InviteCode).order_by(InviteCode.created_at.desc()).all()
        return [_invite_code_to_dict(r) for r in rows]


def set_invite_code_end(code_id: int, valid_to: datetime) -> tuple[Optional[dict], Optional[str]]:
    """Move one code's end date; nothing else on the row changes.

    Returns (invite_code, None), or (None, 'INVITE_CODE_NOT_FOUND' /
    'INVITE_DATE_ORDER'). One conditional UPDATE, so a code deleted meanwhile
    is simply not found.
    """
    with Session() as s:
        changed = (s.query(InviteCode)
                   .filter(InviteCode.id == code_id, InviteCode.valid_from <= valid_to)
                   .update({'valid_to': valid_to}, synchronize_session=False))
        s.commit()
        row = s.query(InviteCode).filter_by(id=code_id).first()
        if not row:
            return None, 'INVITE_CODE_NOT_FOUND'
        if not changed:
            return None, 'INVITE_DATE_ORDER'
        return _invite_code_to_dict(row), None


def delete_invite_code(code_id: int) -> bool:
    with Session() as s:
        row = s.query(InviteCode).filter_by(id=code_id).first()
        if not row:
            return False
        s.delete(row)
        s.commit()
        return True


def validate_invite_code(code: str) -> bool:
    now = datetime.utcnow()
    with Session() as s:
        row = s.query(InviteCode).filter_by(code=code).first()
        if not row:
            return False
        return row.valid_from <= now <= row.valid_to


# ── Wanted (求购) ─────────────────────────────────────────────────────────────
# Mirror of Listing but reversed: the buyer posts, sellers reach out. Price
# is a target range (either bound may be null = "open"). Reach Out opens a
# DM directly — no shared order record — so wanted lives on its own table.

class WantedListing(Base):
    __tablename__ = 'wanted_listings'

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    buyer_username  = Column(String(100), nullable=False, index=True)
    title           = Column(String(100), nullable=False)
    description     = Column(Text,        nullable=False)
    category        = Column(String(50),  nullable=False, default='other')
    contact         = Column(String(200), nullable=False)
    price_min       = Column(Float,       nullable=True)   # null = no floor
    price_max       = Column(Float,       nullable=True)   # null = no ceiling
    condition       = Column(String(20),  nullable=False, default='any')  # any / new / used
    status          = Column(String(20),  nullable=False, default='open') # open / fulfilled / removed
    expires_at      = Column(DateTime,    nullable=True)   # optional self-expire
    created_at      = Column(DateTime,    nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at      = Column(DateTime,    nullable=False,
                             default=lambda: datetime.now(timezone.utc),
                             onupdate=lambda: datetime.now(timezone.utc))
    fulfilled_at    = Column(DateTime,    nullable=True)


def _wanted_to_dict(w: 'WantedListing') -> dict:
    return {
        'id':             w.id,
        'buyer':          w.buyer_username,
        'title':          w.title,
        'description':    w.description,
        'category':       w.category,
        'contact':        w.contact,
        'price_min':      w.price_min,
        'price_max':      w.price_max,
        'condition':      w.condition,
        'status':         w.status,
        'expires_at':     w.expires_at.isoformat() if w.expires_at else None,
        'created_at':     w.created_at.isoformat() if w.created_at else None,
        'fulfilled_at':   w.fulfilled_at.isoformat() if w.fulfilled_at else None,
    }


def create_wanted(buyer: str, title: str, description: str, category: str,
                  contact: str, price_min: float = None, price_max: float = None,
                  condition: str = 'any', expires_at: datetime = None) -> str:
    w = WantedListing(
        buyer_username=buyer, title=title, description=description,
        category=category, contact=contact,
        price_min=price_min, price_max=price_max, condition=condition,
        expires_at=expires_at,
    )
    with Session() as s:
        s.add(w); s.commit(); return w.id


def _wanted_dicts_with_buyer(s, rows):
    """Attach the buyer's display name and avatar to each wanted dict in one
    query. `buyer` stays the username (route key); it is never the label."""
    names = {w.buyer_username for w in rows}
    users = ({u.username: u for u in s.query(User).filter(User.username.in_(names)).all()}
             if names else {})
    out = []
    for w in rows:
        d = _wanted_to_dict(w)
        u = users.get(w.buyer_username)
        d['buyer_display'] = (u.display_name or '') if u else None
        d['buyer_avatar'] = u.avatar_url if u else None
        out.append(d)
    return out


def get_wanted(wanted_id: str) -> Optional[dict]:
    with Session() as s:
        w = s.query(WantedListing).filter_by(id=wanted_id).first()
        return _wanted_dicts_with_buyer(s, [w])[0] if w else None


def _wanted_visible(s, now: datetime):
    """Open posts not past their expiry — the Wanted browse feed."""
    return (s.query(WantedListing)
             .filter(WantedListing.status == 'open')
             .filter((WantedListing.expires_at.is_(None)) | (WantedListing.expires_at > now)))


def list_wanted(category: str = None) -> list[dict]:
    """Open posts, newest first; optionally filtered by category."""
    now = datetime.now(timezone.utc)
    with Session() as s:
        q = _wanted_visible(s, now)
        if category:
            q = q.filter(WantedListing.category == category)
        rows = q.order_by(WantedListing.created_at.desc()).all()
        return _wanted_dicts_with_buyer(s, rows)


def list_my_wanted(buyer: str) -> list[dict]:
    """Everything this buyer has ever posted (open / fulfilled / removed), newest first."""
    with Session() as s:
        rows = (s.query(WantedListing)
                 .filter_by(buyer_username=buyer)
                 .order_by(WantedListing.created_at.desc()).all())
        return _wanted_dicts_with_buyer(s, rows)


def update_wanted(wanted_id: str, buyer: str, **fields) -> bool:
    allowed = {'title', 'description', 'category', 'contact',
               'price_min', 'price_max', 'condition', 'expires_at'}
    with Session() as s:
        w = s.query(WantedListing).filter_by(id=wanted_id, buyer_username=buyer).first()
        if not w:
            return False
        for k, v in fields.items():
            if k in allowed:
                setattr(w, k, v)
        w.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def fulfill_wanted(wanted_id: str, buyer: str) -> bool:
    """Mark as fulfilled (buyer found what they wanted). Row stays, drops out of browse."""
    with Session() as s:
        w = s.query(WantedListing).filter_by(id=wanted_id, buyer_username=buyer, status='open').first()
        if not w:
            return False
        w.status       = 'fulfilled'
        w.fulfilled_at = datetime.now(timezone.utc)
        w.updated_at   = datetime.now(timezone.utc)
        s.commit(); return True


def reopen_wanted(wanted_id: str, buyer: str) -> bool:
    """Undo fulfill — put a wanted post back in the open feed."""
    with Session() as s:
        w = s.query(WantedListing).filter_by(id=wanted_id, buyer_username=buyer, status='fulfilled').first()
        if not w:
            return False
        w.status       = 'open'
        w.fulfilled_at = None
        w.updated_at   = datetime.now(timezone.utc)
        s.commit(); return True


def delete_wanted(wanted_id: str, buyer: str) -> bool:
    with Session() as s:
        w = s.query(WantedListing).filter_by(id=wanted_id, buyer_username=buyer).first()
        if not w:
            return False
        s.delete(w); s.commit(); return True


# ── Sublets (转租) ────────────────────────────────────────────────────────────
# Short-term apartment rentals. Unlike Market listings these do not have a
# price range, a condition grade, or any delivery semantics — they describe
# a specific unit, a date window, and a few attributes. Expired windows drop
# out of the public feed but stay visible to the owner under "My Sublets".

SUBLET_LAYOUTS  = ('studio', '1b1b', '2b1b', '2b2b', '3b2b', '3b3b', '4b2b', 'other')
SUBLET_FURNISHED = ('yes', 'no', 'partial')
SUBLET_STATUSES  = ('open', 'taken', 'removed')
# Housing listing types. 'sublet' is a tenant transfer with a fixed end date;
# 'landlord' is a direct rental that may be open-ended with an optional lease
# term. Legacy rows and unknown values read as 'sublet'.
HOUSING_LISTING_TYPES = ('sublet', 'landlord')
LEASE_MONTHS_MIN, LEASE_MONTHS_MAX = 1, 60


class Sublet(Base):
    __tablename__ = 'sublets'

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner_username  = Column(String(100), nullable=False, index=True)
    # 'sublet' (tenant transfer, end_date required) or 'landlord'
    # (direct rental, end_date may be NULL, optional lease_months).
    listing_type    = Column(String(20),   nullable=False, default='sublet', server_default='sublet')
    apartment       = Column(String(100), nullable=False)
    rent            = Column(Float,        nullable=False)
    start_date      = Column(Date,         nullable=False)
    # Landlord listings may be open-ended; sublets must have a value.
    end_date        = Column(Date,         nullable=True)
    # Optional lease length in months for landlord listings; NULL otherwise.
    lease_months    = Column(Integer,      nullable=True)
    layout          = Column(String(20),   nullable=False, default='other')
    area            = Column(String(100),  nullable=False, default='')
    furnished       = Column(String(20),   nullable=False, default='no')  # yes / no / partial
    description     = Column(Text,         nullable=False, default='')
    contact         = Column(String(200),  nullable=False, default='')
    status          = Column(String(20),   nullable=False, default='open') # open / taken / removed
    created_at      = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at      = Column(DateTime, nullable=False,
                             default=lambda: datetime.now(timezone.utc),
                             onupdate=lambda: datetime.now(timezone.utc))

    images = relationship('SubletImage', back_populates='sublet',
                          cascade='all, delete-orphan',
                          order_by='SubletImage.display_order')


class SubletImage(Base):
    __tablename__ = 'sublet_images'

    id            = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    sublet_id     = Column(String(36), ForeignKey('sublets.id'), nullable=False, index=True)
    r2_url        = Column(String(500), nullable=False)
    r2_key        = Column(String(500), nullable=False)
    display_order = Column(Integer, nullable=False, default=0)

    sublet = relationship('Sublet', back_populates='images')


def _sublet_to_dict(row: Sublet, owner_user: 'User | None' = None) -> dict:
    listing_type = row.listing_type if row.listing_type in HOUSING_LISTING_TYPES else 'sublet'
    return {
        'id':              row.id,
        'owner_username':  row.owner_username,
        'owner_display':   ((owner_user.display_name or '') if owner_user else None),
        'owner_avatar':    owner_user.avatar_url if owner_user else None,
        'listing_type':    listing_type,
        'apartment':       row.apartment,
        'rent':            row.rent,
        'start_date':      row.start_date.isoformat() if row.start_date else None,
        'end_date':        row.end_date.isoformat()   if row.end_date   else None,
        'lease_months':    row.lease_months,
        'layout':          row.layout,
        'area':            row.area or '',
        'furnished':       row.furnished,
        'description':     row.description or '',
        'contact':         row.contact or '',
        'status':          row.status,
        'created_at':      row.created_at.isoformat() if row.created_at else None,
        'updated_at':      row.updated_at.isoformat() if row.updated_at else None,
        'images':          [{'id': img.id, 'url': img.r2_url, 'order': img.display_order}
                            for img in row.images],
    }


def _enrich_sublets(rows: list, s) -> list[dict]:
    usernames = list({r.owner_username for r in rows})
    owners = {u.username: u for u in s.query(User).filter(User.username.in_(usernames)).all()}
    return [_sublet_to_dict(r, owners.get(r.owner_username)) for r in rows]


def create_sublet(owner: str, apartment: str, rent: float,
                  start_date, end_date=None,
                  layout: str = 'other', area: str = '',
                  furnished: str = 'no', description: str = '',
                  contact: str = '',
                  listing_type: str = 'sublet',
                  lease_months: 'int | None' = None) -> str:
    if listing_type not in HOUSING_LISTING_TYPES:
        raise ValueError('BAD_LISTING_TYPE')
    if layout not in SUBLET_LAYOUTS:
        layout = 'other'
    if furnished not in SUBLET_FURNISHED:
        furnished = 'no'
    # Sublets must have an end_date on/after start_date; landlord may be open.
    if listing_type == 'sublet':
        if end_date is None:
            raise ValueError('END_DATE_REQUIRED')
        if start_date is not None and end_date < start_date:
            raise ValueError('END_BEFORE_START')
        lease_months = None
    else:
        if end_date is not None and start_date is not None and end_date < start_date:
            raise ValueError('END_BEFORE_START')
        if lease_months is not None and not (LEASE_MONTHS_MIN <= int(lease_months) <= LEASE_MONTHS_MAX):
            raise ValueError('BAD_LEASE_MONTHS')
        lease_months = int(lease_months) if lease_months is not None else None
    row = Sublet(
        id=str(uuid.uuid4()),
        owner_username=owner,
        listing_type=listing_type,
        apartment=apartment,
        rent=rent,
        start_date=start_date,
        end_date=end_date,
        lease_months=lease_months,
        layout=layout,
        area=area or '',
        furnished=furnished,
        description=description or '',
        contact=contact or '',
    )
    with Session() as s:
        s.add(row); s.commit(); return row.id


def add_sublet_image(sublet_id: str, r2_url: str, r2_key: str, order: int) -> str:
    img = SubletImage(id=str(uuid.uuid4()), sublet_id=sublet_id,
                      r2_url=r2_url, r2_key=r2_key, display_order=order)
    with Session() as s:
        s.add(img); s.commit(); return img.id


def get_sublet(sublet_id: str) -> Optional[dict]:
    with Session() as s:
        row = s.query(Sublet).filter_by(id=sublet_id).first()
        if not row:
            return None
        owner = s.query(User).filter_by(username=row.owner_username).first()
        return _sublet_to_dict(row, owner)


def list_sublets() -> list[dict]:
    """Public feed: open posts that haven't expired.

    Sublet rows with a passed end_date are hidden. Landlord rows and any
    row without an end_date are always shown while status == 'open'.
    """
    from datetime import date as _date
    today = _date.today()
    with Session() as s:
        rows = (s.query(Sublet)
                 .filter(Sublet.status == 'open')
                 .filter(or_(Sublet.end_date == None, Sublet.end_date >= today))  # noqa: E711
                 .order_by(Sublet.created_at.desc()).all())
        return _enrich_sublets(rows, s)


def list_my_sublets(owner: str) -> list[dict]:
    """Everything this owner has posted (open / taken / removed, even expired)."""
    with Session() as s:
        rows = (s.query(Sublet)
                 .filter(Sublet.owner_username == owner)
                 .filter(Sublet.status != 'removed')
                 .order_by(Sublet.created_at.desc()).all())
        return _enrich_sublets(rows, s)


def update_sublet(sublet_id: str, owner: str, **fields) -> bool:
    allowed = {'apartment', 'rent', 'start_date', 'end_date',
               'layout', 'area', 'furnished', 'description', 'contact',
               'listing_type', 'lease_months'}
    if 'listing_type' in fields and fields['listing_type'] not in HOUSING_LISTING_TYPES:
        raise ValueError('BAD_LISTING_TYPE')
    with Session() as s:
        row = s.query(Sublet).filter_by(id=sublet_id, owner_username=owner).first()
        if not row or row.status == 'removed':
            return False
        for k, v in fields.items():
            if k in allowed:
                setattr(row, k, v)
        # Keep post-update invariants consistent.
        if row.listing_type == 'sublet':
            row.lease_months = None
            if row.end_date is None:
                raise ValueError('END_DATE_REQUIRED')
            if row.start_date is not None and row.end_date < row.start_date:
                raise ValueError('END_BEFORE_START')
        else:
            if row.end_date is not None and row.start_date is not None and row.end_date < row.start_date:
                raise ValueError('END_BEFORE_START')
            if row.lease_months is not None and not (LEASE_MONTHS_MIN <= int(row.lease_months) <= LEASE_MONTHS_MAX):
                raise ValueError('BAD_LEASE_MONTHS')
        row.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def mark_sublet_taken(sublet_id: str, owner: str) -> bool:
    with Session() as s:
        row = s.query(Sublet).filter_by(id=sublet_id, owner_username=owner, status='open').first()
        if not row:
            return False
        row.status = 'taken'
        row.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def reopen_sublet(sublet_id: str, owner: str) -> bool:
    with Session() as s:
        row = s.query(Sublet).filter_by(id=sublet_id, owner_username=owner, status='taken').first()
        if not row:
            return False
        row.status = 'open'
        row.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def remove_sublet(sublet_id: str, owner: str) -> Optional[list]:
    """Hard-delete a sublet and its image rows. Returns the r2_keys to clean
    up in R2, or None if the row does not exist or the caller is not owner."""
    with Session() as s:
        row = s.query(Sublet).filter_by(id=sublet_id, owner_username=owner).first()
        if not row:
            return None
        r2_keys = [img.r2_key for img in row.images]
        s.delete(row); s.commit()
        return r2_keys


# ── FX posts (换汇信息板) ─────────────────────────────────────────────────────
# Info-board only. The platform does not broker trades; disclaimers live
# in the UI. Columns kept flat (no images, no multi-leg deals).

FX_DIRECTIONS = ('usd_to_cny', 'cny_to_usd')
FX_METHODS    = ('cash', 'transfer', 'either')
FX_STATUSES   = ('open', 'done', 'removed')


class FxPost(Base):
    __tablename__ = 'fx_posts'

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner_username  = Column(String(100), nullable=False, index=True)
    direction       = Column(String(20),  nullable=False)   # usd_to_cny / cny_to_usd
    amount          = Column(Float,       nullable=False)
    rate            = Column(Float,       nullable=True)    # NULL = at live rate
    method          = Column(String(20),  nullable=False, default='either')  # cash / transfer / either
    area            = Column(String(100), nullable=False, default='')
    note            = Column(Text,        nullable=False, default='')
    status          = Column(String(20),  nullable=False, default='open')
    created_at      = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at      = Column(DateTime, nullable=False,
                             default=lambda: datetime.now(timezone.utc),
                             onupdate=lambda: datetime.now(timezone.utc))


def _fx_to_dict(row: 'FxPost', owner_user: 'User | None' = None) -> dict:
    return {
        'id':              row.id,
        'owner_username':  row.owner_username,
        'owner_display':   ((owner_user.display_name or '') if owner_user else None),
        'owner_avatar':    owner_user.avatar_url if owner_user else None,
        'direction':       row.direction,
        'amount':          row.amount,
        'rate':            row.rate,
        'method':          row.method,
        'area':            row.area or '',
        'note':            row.note or '',
        'status':          row.status,
        'created_at':      row.created_at.isoformat() if row.created_at else None,
        'updated_at':      row.updated_at.isoformat() if row.updated_at else None,
    }


def _enrich_fx(rows: list, s) -> list[dict]:
    usernames = list({r.owner_username for r in rows})
    owners = {u.username: u for u in s.query(User).filter(User.username.in_(usernames)).all()}
    return [_fx_to_dict(r, owners.get(r.owner_username)) for r in rows]


def create_fx_post(owner: str, direction: str, amount: float,
                   rate: Optional[float], method: str,
                   area: str = '', note: str = '') -> str:
    if direction not in FX_DIRECTIONS:
        direction = 'usd_to_cny'
    if method not in FX_METHODS:
        method = 'either'
    row = FxPost(
        id=str(uuid.uuid4()), owner_username=owner,
        direction=direction, amount=amount, rate=rate, method=method,
        area=area or '', note=note or '',
    )
    with Session() as s:
        s.add(row); s.commit(); return row.id


def get_fx_post(post_id: str) -> Optional[dict]:
    with Session() as s:
        row = s.query(FxPost).filter_by(id=post_id).first()
        if not row:
            return None
        owner = s.query(User).filter_by(username=row.owner_username).first()
        return _fx_to_dict(row, owner)


def list_fx_posts() -> list[dict]:
    """Public feed: open posts only, newest first."""
    with Session() as s:
        rows = (s.query(FxPost)
                 .filter(FxPost.status == 'open')
                 .order_by(FxPost.created_at.desc()).all())
        return _enrich_fx(rows, s)


def list_my_fx_posts(owner: str) -> list[dict]:
    """All of this owner's posts (open + done), newest first; removed hidden."""
    with Session() as s:
        rows = (s.query(FxPost)
                 .filter(FxPost.owner_username == owner)
                 .filter(FxPost.status != 'removed')
                 .order_by(FxPost.created_at.desc()).all())
        return _enrich_fx(rows, s)


def update_fx_post(post_id: str, owner: str, **fields) -> bool:
    allowed = {'direction', 'amount', 'rate', 'method', 'area', 'note'}
    with Session() as s:
        row = s.query(FxPost).filter_by(id=post_id, owner_username=owner).first()
        if not row or row.status == 'removed':
            return False
        for k, v in fields.items():
            if k in allowed:
                setattr(row, k, v)
        row.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def mark_fx_done(post_id: str, owner: str) -> bool:
    with Session() as s:
        row = s.query(FxPost).filter_by(id=post_id, owner_username=owner, status='open').first()
        if not row:
            return False
        row.status = 'done'
        row.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def reopen_fx_post(post_id: str, owner: str) -> bool:
    with Session() as s:
        row = s.query(FxPost).filter_by(id=post_id, owner_username=owner, status='done').first()
        if not row:
            return False
        row.status = 'open'
        row.updated_at = datetime.now(timezone.utc)
        s.commit(); return True


def delete_fx_post(post_id: str, owner: str) -> bool:
    with Session() as s:
        row = s.query(FxPost).filter_by(id=post_id, owner_username=owner).first()
        if not row:
            return False
        s.delete(row); s.commit(); return True


# ── Deals + Reviews + Profile Wall ────────────────────────────────────────────
# 买卖双方互评 + 个人留言墙.

DEAL_STATUSES  = ('open', 'rated', 'closed')
# Review tags are language-neutral codes; the client renders them through its
# dictionary. Rows written before 2026-12 hold the Chinese text, so writes
# accept either form and every read maps the legacy text to its code. No
# backfill: the mapping on read keeps old rows readable without touching them.
REVIEW_TAGS    = {'onTime', 'asDescribed', 'friendly', 'wellPacked'}
LEGACY_REVIEW_TAG_MAP = {
    '准时':     'onTime',
    '描述相符': 'asDescribed',
    '态度好':   'friendly',
    '包装仔细': 'wellPacked',
}


def normalize_review_tags(raw) -> list:
    """JSON text or list -> list of tag codes. Legacy Chinese values map to
    their code; anything else passes through unchanged (validation is the
    caller's job). Malformed input yields []."""
    tags = raw
    if isinstance(raw, str):
        try:
            tags = json.loads(raw or '[]')
        except (ValueError, TypeError):
            return []
    if not isinstance(tags, list):
        return []
    return [LEGACY_REVIEW_TAG_MAP.get(t, t) for t in tags]
REVIEW_BLIND_DAYS = 7  # blind window: other party's review hidden until both submit or 7 days pass


class Deal(Base):
    __tablename__ = 'deals'

    id          = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    listing_id  = Column(String(36), nullable=False, index=True)
    seller      = Column(String(100), nullable=False, index=True)
    buyer       = Column(String(100), nullable=False, index=True)
    status      = Column(String(20),  nullable=False, default='open')  # open / rated / closed
    created_at  = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    closed_at   = Column(DateTime, nullable=True)


class Review(Base):
    __tablename__ = 'reviews'
    __table_args__ = (
        UniqueConstraint('deal_id', 'from_user', name='uq_review_deal_from'),
    )

    id          = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    deal_id     = Column(String(36), nullable=False, index=True)
    from_user   = Column(String(100), nullable=False, index=True)
    to_user     = Column(String(100), nullable=False, index=True)
    rating      = Column(Integer, nullable=False)   # 1-5
    tags        = Column(Text, nullable=False, default='[]')  # JSON list
    note        = Column(String(200), nullable=True)
    created_at  = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class UserSeenMark(Base):
    __tablename__ = 'user_seen_marks'

    username = Column(String(100), primary_key=True, nullable=False)
    surface  = Column(String(32), primary_key=True, nullable=False)
    seen_at  = Column(DateTime, nullable=False)


class ProfileWallPost(Base):
    __tablename__ = 'profile_wall'

    id            = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    profile_user  = Column(String(100), nullable=False, index=True)
    author        = Column(String(100), nullable=False, index=True)
    content       = Column(Text, nullable=False)
    created_at    = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    deleted       = Column(Boolean, nullable=False, default=False)


def _deal_to_dict(d: Deal) -> dict:
    return {
        'id':          d.id,
        'listing_id':  d.listing_id,
        'seller':      d.seller,
        'buyer':       d.buyer,
        'status':      d.status,
        'created_at':  d.created_at.isoformat() if d.created_at else None,
        'closed_at':   d.closed_at.isoformat() if d.closed_at else None,
    }


def _review_to_dict(r: Review) -> dict:
    tags = normalize_review_tags(r.tags)
    return {
        'id':         r.id,
        'deal_id':    r.deal_id,
        'from_user':  r.from_user,
        'to_user':    r.to_user,
        'rating':     r.rating,
        'tags':       tags,
        'note':       r.note or '',
        'created_at': r.created_at.isoformat() if r.created_at else None,
    }


def create_deal(listing_id: str, seller: str, buyer: str) -> Optional[dict]:
    """Return the listing's single open deal, only while it remains sold."""
    if not buyer or buyer == seller:
        return None
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        listing = s.get(Listing, listing_id)
        if not listing or listing.status != 'sold' or listing.seller_username != seller:
            return None
        existing = s.query(Deal).filter_by(listing_id=listing_id, status='open').first()
        if existing:
            return _deal_to_dict(existing)
        d = Deal(id=str(uuid.uuid4()), listing_id=listing_id,
                 seller=seller, buyer=buyer, status='open')
        s.add(d)
        s.commit()
        return _deal_to_dict(d)


def get_deal(deal_id: str) -> Optional[dict]:
    with Session() as s:
        d = s.query(Deal).filter_by(id=deal_id).first()
        return _deal_to_dict(d) if d else None


def get_open_deal(listing_id: str) -> Optional[dict]:
    """The listing's deal that still waits for a review, if it has one."""
    with Session() as s:
        d = s.query(Deal).filter_by(listing_id=listing_id, status='open').first()
        return _deal_to_dict(d) if d else None


def get_pending_deals_for(username: str) -> list[dict]:
    """Deals where user is a party and has not yet posted their review."""
    with Session() as s:
        deals = s.query(Deal).filter(
            Deal.status != 'closed',
            or_(Deal.seller == username, Deal.buyer == username),
        ).order_by(Deal.created_at.desc()).all()
        out = []
        for d in deals:
            mine = s.query(Review).filter_by(deal_id=d.id, from_user=username).first()
            if mine:
                continue
            other = d.buyer if d.seller == username else d.seller
            listing = s.query(Listing).filter_by(id=d.listing_id).first()
            other_user = s.query(User).filter_by(username=other).first()
            out.append({
                **_deal_to_dict(d),
                'other':         other,
                'other_display': (other_user.display_name or '') if other_user else None,
                'other_avatar':  other_user.avatar_url if other_user else None,
                'counterpart':   {
                    'username':     other,
                    'display_name': (other_user.display_name or '') if other_user else None,
                    'avatar_url':   other_user.avatar_url if other_user else None,
                },
                'my_role':       'seller' if d.seller == username else 'buyer',
                'listing_title': listing.title if listing else None,
                'listing_price': listing.price if listing else None,
                'thumb':         listing.images[0].r2_url if listing and listing.images else None,
            })
        return out


def post_review(deal_id: str, from_user: str, rating: int,
                tags: list, note: str = '') -> tuple[Optional[dict], Optional[str]]:
    """Return (review_dict, error_code). error codes: not_found / not_party /
    duplicate / bad_rating / bad_tag."""
    if not isinstance(rating, int) or rating < 1 or rating > 5:
        return None, 'bad_rating'
    tags = tags or []
    if not isinstance(tags, list):
        return None, 'bad_tag'
    tags = normalize_review_tags(tags)
    for t in tags:
        if t not in REVIEW_TAGS:
            return None, 'bad_tag'
    note = (note or '').strip()[:200]
    with Session() as s:
        d = s.query(Deal).filter_by(id=deal_id).first()
        if not d or d.status == 'closed':
            return None, 'not_found'
        if from_user not in (d.seller, d.buyer):
            return None, 'not_party'
        existing = s.query(Review).filter_by(deal_id=deal_id, from_user=from_user).first()
        if existing:
            return None, 'duplicate'
        to_user = d.buyer if from_user == d.seller else d.seller
        r = Review(id=str(uuid.uuid4()), deal_id=deal_id,
                   from_user=from_user, to_user=to_user,
                   rating=rating, tags=json.dumps(tags, ensure_ascii=False),
                   note=note)
        s.add(r)
        # If both sides now have reviews, flip deal to rated.
        other_review = s.query(Review).filter_by(deal_id=deal_id, from_user=to_user).first()
        if other_review:
            d.status = 'rated'
            d.closed_at = datetime.now(timezone.utc)
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            return None, 'duplicate'
        s.refresh(r)
        return _review_to_dict(r), None


def revealed_reviews_for_deal(deal_id: str) -> list[dict]:
    """Reviews for this deal that are now visible (both sides submitted or blind
    window passed). Used to settle XP after each submit without leaking ratings
    during the blind window."""
    now = datetime.now(timezone.utc)
    with Session() as s:
        reviews = s.query(Review).filter_by(deal_id=deal_id).all()
        if not reviews:
            return []
        cp_map = {}
        for r in reviews:
            cps = [other for other in reviews if other.id != r.id]
            cp_map[r.id] = cps[0] if cps else None
        return [
            {'to_user': r.to_user, 'rating': r.rating, 'deal_id': r.deal_id}
            for r in reviews
            if _review_visible(r, cp_map[r.id], now)
        ]


def _review_visible(r: Review, other_review: Optional[Review], now: datetime) -> bool:
    """Blind review rule: if both sides rated OR older than REVIEW_BLIND_DAYS (7), visible."""
    if other_review is not None:
        return True
    created = r.created_at
    if created and created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if created is None:
        return True
    age = now - created
    return age.days >= REVIEW_BLIND_DAYS


def get_reviews_for_user(username: str) -> dict:
    """Return {reviews, avg, count}. Hidden reviews appear as placeholders."""
    now = datetime.now(timezone.utc)
    with Session() as s:
        rows = s.query(Review).filter_by(to_user=username) \
                              .order_by(Review.created_at.desc()).all()
        # Pre-fetch the counterpart reviews keyed by deal_id
        deal_ids = list({r.deal_id for r in rows})
        counterparts = {}
        if deal_ids:
            for cp in s.query(Review).filter(Review.deal_id.in_(deal_ids),
                                              Review.to_user != username).all():
                counterparts[cp.deal_id] = cp
        # Resolve author display
        authors = list({r.from_user for r in rows})
        author_users = {u.username: u for u in s.query(User).filter(User.username.in_(authors)).all()} if authors else {}
        # Resolve listing titles via deals
        deals_map = {}
        if deal_ids:
            for d in s.query(Deal).filter(Deal.id.in_(deal_ids)).all():
                deals_map[d.id] = d
        listing_ids = list({d.listing_id for d in deals_map.values()})
        listings_map = {}
        if listing_ids:
            for lst in s.query(Listing).filter(Listing.id.in_(listing_ids)).all():
                listings_map[lst.id] = lst
        out = []
        total = 0
        count = 0
        for r in rows:
            cp = counterparts.get(r.deal_id)
            visible = _review_visible(r, cp, now)
            au = author_users.get(r.from_user)
            deal = deals_map.get(r.deal_id)
            # Reviews on a closed deal (seller restored the listing) are hidden.
            if deal and deal.status == 'closed':
                continue
            lst = listings_map.get(deal.listing_id) if deal else None
            base = {
                'id':            r.id,
                'deal_id':       r.deal_id,
                'from_user':     r.from_user,
                'from_display':  (au.display_name if au else r.from_user) or r.from_user,
                'from_avatar':   au.avatar_url if au else None,
                'listing_title': lst.title if lst else None,
                'created_at':    r.created_at.isoformat() if r.created_at else None,
                'hidden':        not visible,
            }
            if visible:
                base.update({'rating': r.rating, 'tags': normalize_review_tags(r.tags),
                             'note': r.note or ''})
                total += r.rating
                count += 1
            out.append(base)
        avg = round(total / count, 2) if count else None
        return {'reviews': out, 'avg': avg, 'count': count}


def get_user_rating_summary(username: str) -> dict:
    """Compact {avg, count} using only visible reviews. Cheap enough to call
    per card; callers that need the full list use get_reviews_for_user."""
    r = get_reviews_for_user(username)
    return {'avg': r['avg'], 'count': r['count']}


def get_candidate_buyers(seller: str, listing_id: str) -> list[dict]:
    """People who had private chat with seller mentioning this listing (a card
    the seller sent on their own does not count: nobody asked).
    Falls back to the seller's friends when nothing matches.
    Each result has {username, display_name, avatar_url, reason}.
    """
    chat_candidates = set()
    with Session() as s:
        rows = s.query(PrivateChatMessage).filter(
            or_(PrivateChatMessage.room_key.like(f'{seller}:%'),
                PrivateChatMessage.room_key.like(f'%:{seller}')),
            PrivateChatMessage.content.like(f'%{listing_id}%'),
            ~PrivateChatMessage.content.startswith('[sys:listing]'),
        ).all()
        for r in rows:
            parts = r.room_key.split(':', 1)
            if len(parts) != 2:
                continue
            a, b = parts
            other = b if a == seller else a
            if other and other != seller:
                chat_candidates.add(other)
    fallback = False
    candidates = chat_candidates
    if not candidates:
        candidates = {u for u in get_friends(seller) if u != seller}
        fallback = True
    if not candidates:
        return []
    with Session() as s:
        users = {u.username: u for u in s.query(User).filter(User.username.in_(list(candidates))).all()}
    out = []
    for un in sorted(candidates):
        if un not in users:
            continue
        u = users[un]
        out.append({
            'username':     un,
            'display_name': u.display_name or un,
            'avatar_url':   u.avatar_url,
            'reason':       'friend' if fallback else 'chat',
        })
    return out


# ── Per-user seen watermarks ──────────────────────────────────────────────────

def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get_seen_mark(username: str, surface: str) -> Optional[datetime]:
    with Session() as s:
        row = s.get(UserSeenMark, (username, surface))
        return row.seen_at if row else None


def ensure_seen_mark(username: str, surface: str) -> datetime:
    mark = get_seen_mark(username, surface)
    if mark is not None:
        return mark
    with Session() as s:
        s.execute(sqlite_insert(UserSeenMark).values(
            username=username, surface=surface, seen_at=_utcnow(),
        ).on_conflict_do_nothing(index_elements=['username', 'surface']))
        mark = s.get(UserSeenMark, (username, surface)).seen_at
        s.commit()
        return mark


def touch_seen_mark(username: str, surface: str) -> datetime:
    with Session() as s:
        stmt = sqlite_insert(UserSeenMark).values(
            username=username, surface=surface, seen_at=_utcnow(),
        )
        s.execute(stmt.on_conflict_do_update(
            index_elements=['username', 'surface'],
            set_={'seen_at': func.max(UserSeenMark.seen_at, stmt.excluded.seen_at)},
        ))
        mark = s.get(UserSeenMark, (username, surface)).seen_at
        s.commit()
        return mark


# ── Profile wall helpers ─────────────────────────────────────────────────────

import re as _re
_URL_RE = _re.compile(r'https?://', _re.IGNORECASE)
WALL_MAX_LEN     = 200
WALL_DAILY_LIMIT = 5


def _wall_post_to_dict(p: ProfileWallPost, author_user: Optional[User] = None) -> dict:
    return {
        'id':            p.id,
        'profile_user':  p.profile_user,
        'author':        p.author,
        'author_display':(author_user.display_name if author_user else p.author) or p.author,
        'author_avatar': author_user.avatar_url if author_user else None,
        'content':       p.content,
        'created_at':    p.created_at.isoformat() if p.created_at else None,
    }


def count_wall_posts_today(author: str) -> int:
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    with Session() as s:
        return s.query(func.count(ProfileWallPost.id)).filter(
            ProfileWallPost.author == author,
            ProfileWallPost.deleted == False,
            ProfileWallPost.created_at >= start,
        ).scalar() or 0


def create_wall_post(profile_user: str, author: str, content: str) -> dict:
    p = ProfileWallPost(id=str(uuid.uuid4()),
                        profile_user=profile_user, author=author, content=content)
    with Session() as s:
        s.add(p)
        s.commit()
        author_user = s.query(User).filter_by(username=author).first()
        return _wall_post_to_dict(p, author_user)


def list_wall_posts(profile_user: str, limit: int = 20, offset: int = 0, exclusion=None) -> list[dict]:
    with Session() as s:
        query = s.query(ProfileWallPost).filter_by(profile_user=profile_user, deleted=False)
        if exclusion is not None:
            query = exclusion.query(query, 'wall_post', ProfileWallPost.id, ProfileWallPost.author)
        rows = (query.order_by(ProfileWallPost.created_at.desc())
                .offset(max(0, offset)).limit(max(1, min(limit, 100))).all())
        authors = {u.username: u for u in s.query(User)
                   .filter(User.username.in_({r.author for r in rows})).all()}
        return [_wall_post_to_dict(r, authors.get(r.author)) for r in rows]


def delete_wall_post(profile_user: str, post_id: str, requester: str, is_admin: bool = False) -> bool:
    with Session() as s:
        row = s.query(ProfileWallPost).filter_by(id=post_id, profile_user=profile_user,
                                                  deleted=False).first()
        if not row:
            return False
        if row.author != requester and not is_admin:
            return False
        row.deleted = True
        s.commit()
        return True


# ── MarketMeetup helpers ─────────────────────────────────────────────────────

def _meetup_to_dict(m: MarketMeetup) -> dict:
    return {
        'id':          m.id,
        'listing_id':  m.listing_id,
        'seller':      m.seller,
        'buyer':       m.buyer,
        'proposed_by': m.proposed_by,
        'at':          m.at.isoformat() + 'Z',
        'status':      m.status,
        'notified_at': m.notified_at.isoformat() + 'Z' if m.notified_at else None,
        'created_at':  m.created_at.isoformat() + 'Z',
    }


MAX_MEETUP_DAYS = 30

# A meetup still on the table: it can be accepted, rescheduled or cancelled.
# declined / cancelled / superseded are terminal and never come back.
MEETUP_LIVE_STATUSES = ('pending', 'accepted')
MEETUP_STATUSES = ('pending', 'accepted', 'declined', 'cancelled', 'superseded')


def create_meetup(listing_id: str, seller: str, buyer: str,
                  proposed_by: str, at_utc: datetime) -> dict:
    """Persist a meetup proposal and return the dict."""
    row = MarketMeetup(
        listing_id=listing_id, seller=seller, buyer=buyer,
        proposed_by=proposed_by, at=at_utc, status='pending',
    )
    with Session() as s:
        s.add(row)
        s.commit()
        s.refresh(row)
        return _meetup_to_dict(row)


def get_meetup(meetup_id: str) -> Optional[dict]:
    with Session() as s:
        row = s.query(MarketMeetup).filter_by(id=meetup_id).first()
        return _meetup_to_dict(row) if row else None


def update_meetup_status(meetup_id: str, status: str) -> Optional[dict]:
    with Session() as s:
        row = s.query(MarketMeetup).filter_by(id=meetup_id).first()
        if not row:
            return None
        row.status = status
        s.commit()
        s.refresh(row)
        return _meetup_to_dict(row)


def supersede_live_meetups(listing_id: str, seller: str, buyer: str,
                           exclude_id: Optional[str] = None,
                           statuses: tuple = MEETUP_LIVE_STATUSES) -> list[dict]:
    """Mark every live meetup for this listing + pair `superseded`.

    Called before a new proposal is stored (and when a pending row is accepted
    while an older accepted one still exists), so one pair never has two
    meetups competing for the same listing. Returns the rows that changed,
    already in their new state, so the caller can send one update card each.
    """
    with Session() as s:
        q = (
            s.query(MarketMeetup)
             .filter(
                 MarketMeetup.listing_id == listing_id,
                 MarketMeetup.seller == seller,
                 MarketMeetup.buyer == buyer,
                 MarketMeetup.status.in_(statuses),
             )
        )
        if exclude_id:
            q = q.filter(MarketMeetup.id != exclude_id)
        rows = q.all()
        for r in rows:
            r.status = 'superseded'
        s.commit()
        return [_meetup_to_dict(r) for r in rows]


def cancel_meetup(meetup_id: str) -> Optional[dict]:
    """pending/accepted -> cancelled. Returns None when the row is not live."""
    with Session() as s:
        row = s.query(MarketMeetup).filter_by(id=meetup_id).first()
        if not row or row.status not in MEETUP_LIVE_STATUSES:
            return None
        row.status = 'cancelled'
        s.commit()
        s.refresh(row)
        return _meetup_to_dict(row)


def delete_history_meetups(ids: list[str], username: str) -> dict:
    """Delete shared history rows only; keep authorization in the DELETE itself."""
    done, skipped = [], []
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with Session() as s:
        for mid in dict.fromkeys(ids):
            deleted = (s.query(MarketMeetup).filter(
                MarketMeetup.id == mid,
                or_(MarketMeetup.seller == username, MarketMeetup.buyer == username),
                or_(MarketMeetup.status.in_(('cancelled', 'superseded', 'declined')),
                    MarketMeetup.at < now),
            ).delete(synchronize_session=False))
            (done if deleted else skipped).append(mid)
        s.commit()
    # Missing, unauthorized and live rows are indistinguishable to the caller.
    return {'ok': done, 'skipped': skipped}


def get_meetups_for_user(username: str, limit: int = 200) -> list[dict]:
    """Every meetup where `username` is seller or buyer, for the Market agenda.

    Each row carries `listing_title` and `other_user` (the other party's
    username, which is the chat room key) plus `other_display` /
    `other_avatar` so the page can open the right room with the right header
    and needs no second request. Order: pending first, then by time, newest
    first; the page regroups into Upcoming / Pending / History itself.
    """
    with Session() as s:
        rows = (
            s.query(MarketMeetup, Listing.title)
             .outerjoin(Listing, Listing.id == MarketMeetup.listing_id)
             .filter(or_(MarketMeetup.seller == username, MarketMeetup.buyer == username))
             .order_by(MarketMeetup.at.desc())
             .limit(limit).all()
        )
        others = {m.buyer if m.seller == username else m.seller for m, _t in rows}
        people = {u.username: u for u in s.query(User).filter(User.username.in_(others)).all()} if others else {}
    out = []
    for m, title in rows:
        d = _meetup_to_dict(m)
        d.pop('notified_at', None)
        other = m.buyer if m.seller == username else m.seller
        u = people.get(other)
        d['listing_title'] = title or ''
        d['other_user']    = other
        d['other_display'] = (u.display_name or '') if u else None
        d['other_avatar']  = u.avatar_url if u else None
        out.append(d)
    out.sort(key=lambda d: d['status'] != 'pending')   # stable: keeps at-desc inside each group
    return out


def get_meetups_for_room(seller: str, buyer: str) -> list[dict]:
    """All meetups (any status) for a seller-buyer pair, newest first."""
    with Session() as s:
        rows = (
            s.query(MarketMeetup)
             .filter(
                 MarketMeetup.seller == seller,
                 MarketMeetup.buyer == buyer,
             )
             .order_by(MarketMeetup.created_at.desc())
             .limit(20).all()
        )
        return [_meetup_to_dict(r) for r in rows]


def get_pending_meetup_reminders(now_utc: datetime) -> list[dict]:
    """Accepted meetups whose time is ≤ now+15 min and have not been notified."""
    cutoff = now_utc + timedelta(minutes=15)
    with Session() as s:
        rows = (
            s.query(MarketMeetup)
             .filter(
                 MarketMeetup.status == 'accepted',
                 MarketMeetup.at <= cutoff,
                 MarketMeetup.notified_at == None,
             ).all()
        )
        return [_meetup_to_dict(r) for r in rows]


def mark_meetup_notified(meetup_id: str, now_utc: datetime) -> None:
    with Session() as s:
        row = s.query(MarketMeetup).filter_by(id=meetup_id).first()
        if row and row.notified_at is None:
            row.notified_at = now_utc
            s.commit()


def get_upcoming_meetups_for_user(username: str) -> list[dict]:
    """Accepted meetups in the future for a user (as seller or buyer)."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC to match stored column
    with Session() as s:
        rows = (
            s.query(MarketMeetup)
             .filter(
                 MarketMeetup.status == 'accepted',
                 MarketMeetup.at > now,
                 or_(MarketMeetup.seller == username, MarketMeetup.buyer == username),
             )
             .order_by(MarketMeetup.at.asc())
             .limit(5).all()
        )
        return [_meetup_to_dict(r) for r in rows]


# ── Price offers ─────────────────────────────────────────────────────────────
OFFER_TTL_HOURS = 72
OFFER_MAX_RATIO = 2.0
OFFER_LIVE_STATUSES = ('pending',)
OFFER_STATUSES = ('pending', 'accepted', 'declined', 'withdrawn', 'expired', 'superseded')


class OfferError(ValueError):
    def __init__(self, code, message, http_status=400, **params):
        super().__init__(message)
        self.code, self.http_status, self.params = code, http_status, params


def _offer_to_dict(row):
    def utc(value):
        return value.replace(tzinfo=None).isoformat() + 'Z' if value else None
    return {key: getattr(row, key) for key in (
        'id', 'listing_id', 'seller', 'buyer', 'amount', 'list_price', 'message',
        'status', 'decline_reason',
    )} | {key: utc(getattr(row, key)) for key in ('expires_at', 'created_at', 'responded_at')}


def _agreed_offer_price(listing):
    if listing.status != 'reserved' or not listing.reserved_for:
        return None
    from sqlalchemy.orm import object_session
    s = object_session(listing)
    if s is None:
        return None
    row = s.query(ListingOffer).filter_by(listing_id=listing.id, buyer=listing.reserved_for,
                                         status='accepted').order_by(ListingOffer.responded_at.desc()).first()
    return row.amount if row else None


def _expire_stale_offers(s, now=None):
    now = now or datetime.utcnow()
    s.query(ListingOffer).filter(ListingOffer.status == 'pending', ListingOffer.expires_at < now).update(
        {'status': 'expired', 'responded_at': now}, synchronize_session='fetch')


def _validate_offer_amount(raw, price):
    import math
    try:
        amount = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise OfferError('OFFER_AMOUNT_INVALID', 'Enter a positive amount.')
    if isinstance(raw, bool) or not math.isfinite(amount) or amount <= 0:
        raise OfferError('OFFER_AMOUNT_INVALID', 'Enter a positive amount.')
    if round(amount, 2) != amount:
        raise OfferError('OFFER_AMOUNT_PRECISION', 'Use at most two decimal places.')
    if amount == price:
        raise OfferError('OFFER_EQUALS_PRICE', 'That is the list price; message the seller instead.')
    if amount > price * OFFER_MAX_RATIO:
        raise OfferError('OFFER_TOO_HIGH', 'Offer cannot exceed twice the list price.', max=price * OFFER_MAX_RATIO)
    return amount


def create_offer(listing_id, seller, buyer, amount, message=None):
    """Serialize proposal creation with listing changes, supersedes and the daily cap."""
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        listing = s.get(Listing, listing_id)
        if not listing:
            raise OfferError('LISTING_NOT_FOUND', 'Listing not found.', 404)
        if listing.status not in ('active', 'reserved'):
            raise OfferError('LISTING_UNAVAILABLE', 'Listing is not available.')
        if listing.seller_username == buyer:
            raise OfferError('OWN_LISTING', 'That is your own listing.', 403)
        if not listing.negotiable:
            raise OfferError('NOT_NEGOTIABLE', 'This listing has a fixed price.', 403)
        amount = _validate_offer_amount(amount, listing.price)
        if message is not None and (not isinstance(message, str) or len(message) > 200):
            raise OfferError('OFFER_MESSAGE_TOO_LONG', 'Message must be at most 200 characters.')
        now = datetime.utcnow()
        _expire_stale_offers(s, now)
        count = s.query(ListingOffer).filter(ListingOffer.listing_id == listing_id, ListingOffer.buyer == buyer,
                                             ListingOffer.created_at >= now - timedelta(hours=24)).count()
        if count >= 5:
            raise OfferError('OFFER_RATE_LIMITED', 'You can send five offers per listing each day.', 429)
        old = s.query(ListingOffer).filter_by(listing_id=listing_id, buyer=buyer, status='pending').all()
        for row in old:
            row.status, row.responded_at = 'superseded', now
        row = ListingOffer(listing_id=listing_id, seller=listing.seller_username, buyer=buyer,
                           amount=amount, list_price=listing.price, message=(message or '').strip() or None,
                           status='pending', created_at=now, expires_at=now + timedelta(hours=OFFER_TTL_HOURS))
        s.add(row)
        s.flush()
        result = _offer_to_dict(row)
        result['superseded'] = [_offer_to_dict(o) for o in old]
        s.commit()
        return result


def get_offer(offer_id):
    with Session() as s:
        _expire_stale_offers(s)
        row = s.get(ListingOffer, offer_id)
        out = _offer_to_dict(row) if row else None
        s.commit()
        return out


def _pending_offer(s, offer_id, actor=None, seller_only=False):
    row = s.get(ListingOffer, offer_id)
    if not row:
        raise OfferError('OFFER_NOT_FOUND', 'Offer not found.', 404)
    if actor is not None:
        if seller_only and actor == row.buyer:
            raise OfferError('OFFER_SELLER_ONLY', 'Only the seller can respond.', 403)
        if actor != (row.seller if seller_only else row.buyer):
            raise OfferError('OFFER_NOT_PARTICIPANT', 'You cannot change this offer.', 403)
    now = datetime.utcnow()
    if row.status == 'pending' and row.expires_at < now:
        row.status, row.responded_at = 'expired', now
        s.commit()
    if row.status == 'expired':
        raise OfferError('OFFER_EXPIRED', 'This offer has expired.', 409)
    if row.status != 'pending':
        raise OfferError('OFFER_NOT_PENDING', 'This offer is no longer pending.', 409, status=row.status)
    return row


def accept_offer(offer_id, seller):
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        row = _pending_offer(s, offer_id, seller, seller_only=True)
        listing = s.get(Listing, row.listing_id)
        if not listing or listing.seller_username != seller or listing.status not in ('active', 'reserved') or not listing.negotiable:
            raise OfferError('LISTING_UNAVAILABLE', 'Listing is no longer available.', 409)
        now = datetime.utcnow()
        _expire_stale_offers(s, now)
        row.status, row.responded_at = 'accepted', now
        listing.status, listing.reserved_for, listing.updated_at = 'reserved', row.buyer, now
        others = s.query(ListingOffer).filter(ListingOffer.listing_id == row.listing_id,
                                               ListingOffer.id != row.id, ListingOffer.status == 'pending').all()
        for other in others:
            other.status, other.decline_reason, other.responded_at = 'declined', 'other_accepted', now
        s.flush()
        result = (_offer_to_dict(row), _listing_to_dict(listing), [_offer_to_dict(o) for o in others])
        s.commit()
        return result


def set_offer_status(offer_id, status, reason=None, actor=None):
    if status not in ('declined', 'withdrawn'):
        raise ValueError('Use accept_offer for acceptance.')
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        row = _pending_offer(s, offer_id, actor, seller_only=status == 'declined')
        if status == 'declined':
            listing = s.get(Listing, row.listing_id)
            if not listing or listing.status not in ('active', 'reserved'):
                raise OfferError('LISTING_UNAVAILABLE', 'Listing is no longer available.', 409)
        row.status, row.decline_reason, row.responded_at = status, reason, datetime.utcnow()
        result = _offer_to_dict(row)
        s.commit()
        return result


def decline_pending_offers(listing_id, reason, exclude_id=None):
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        _expire_stale_offers(s)
        query = s.query(ListingOffer).filter_by(listing_id=listing_id, status='pending')
        if exclude_id:
            query = query.filter(ListingOffer.id != exclude_id)
        rows = query.all()
        for row in rows:
            row.status, row.decline_reason, row.responded_at = 'declined', reason, datetime.utcnow()
        result = [_offer_to_dict(o) for o in rows]
        s.commit()
        return result


def supersede_live_offers(listing_id, buyer):
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        _expire_stale_offers(s)
        rows = s.query(ListingOffer).filter_by(listing_id=listing_id, buyer=buyer, status='pending').all()
        for row in rows:
            row.status, row.responded_at = 'superseded', datetime.utcnow()
        result = [_offer_to_dict(o) for o in rows]
        s.commit()
        return result


def _enriched_offers(s, rows, username):
    ids = {o.listing_id for o in rows}
    listings = {r.id: r for r in s.query(Listing).filter(Listing.id.in_(ids)).all()} if ids else {}
    others = {o.buyer if o.seller == username else o.seller for o in rows}
    people = {u.username: u for u in s.query(User).filter(User.username.in_(others)).all()} if others else {}
    result = []
    for row in rows:
        d = _offer_to_dict(row)
        listing = listings.get(row.listing_id)
        other = row.buyer if row.seller == username else row.seller
        person = people.get(other)
        d.update(listing_title=listing.title if listing else '', listing_status=listing.status if listing else 'removed',
                 other_display=(person.display_name or '') if person else None,
                 other_avatar=person.avatar_url if person else None)
        result.append(d)
    return result


def get_offers_for_user(username, role='all'):
    with Session() as s:
        _expire_stale_offers(s)
        query = s.query(ListingOffer)
        if role == 'seller':
            query = query.filter_by(seller=username)
        elif role == 'buyer':
            query = query.filter_by(buyer=username)
        else:
            query = query.filter(or_(ListingOffer.seller == username, ListingOffer.buyer == username))
        rows = query.order_by(case((ListingOffer.status == 'pending', 0), else_=1), ListingOffer.created_at.desc()).all()
        result = _enriched_offers(s, rows, username)
        s.commit()
        return result


def get_offers_for_listing(listing_id):
    with Session() as s:
        _expire_stale_offers(s)
        rows = s.query(ListingOffer).filter_by(listing_id=listing_id).order_by(
            case((ListingOffer.status == 'pending', 0), else_=1), ListingOffer.created_at.desc()).all()
        listing = s.get(Listing, listing_id)
        result = _enriched_offers(s, rows, listing.seller_username if listing else '')
        s.commit()
        return result


def pending_offer_counts(listing_ids):
    with Session() as s:
        _expire_stale_offers(s)
        result = dict(s.query(ListingOffer.listing_id, func.count(ListingOffer.id)).filter(
            ListingOffer.listing_id.in_(listing_ids), ListingOffer.status == 'pending',
        ).group_by(ListingOffer.listing_id).all())
        s.commit()
        return result
