"""Farm's additive schema and economy. All writes begin with BEGIN IMMEDIATE.

The SQLite writer lock is acquired *before* reading balances, plot counts or
unlocks. Conditional UPDATEs and ledger inserts commit or roll back together.
Days use Chicago; timestamps are naive UTC, like pet_db and xp_db.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import math
import random

from sqlalchemy import Column, DateTime, Index, Integer, String, create_engine, event, func, select, text, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import declarative_base, sessionmaker

from Backend.Controller import farm_config as cfg, xp_db
from Backend.Service.ai.service import today_key


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


DB_PATH = '_data/market.db'
engine = create_engine(f'sqlite:///{DB_PATH}', echo=False,
                       connect_args={'check_same_thread': False, 'timeout': 30})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()
_SQLITE_INT_MAX = (1 << 63) - 1


class FarmPlot(Base):
    __tablename__ = 'farm_plots'
    owner = Column(String(100), primary_key=True)
    slot = Column(Integer, primary_key=True)
    crop = Column(String(16))
    planted_at = Column(DateTime)
    ready_at = Column(DateTime)
    wither_at = Column(DateTime)
    yield_total = Column(Integer, nullable=False, default=0, server_default='0')
    yield_left = Column(Integer, nullable=False, default=0, server_default='0')
    crop_seq = Column(Integer, nullable=False, default=0, server_default='0')
    fertilizer_used = Column(Integer, nullable=False, default=0, server_default='0')
    fruits_taken = Column(Integer, nullable=False, default=0, server_default='0')
    next_fruit_at = Column(DateTime)
    notified_ready_seq = Column(Integer, nullable=False, default=0, server_default='0')
    updated_at = Column(DateTime, nullable=False, default=_utcnow)
    __table_args__ = (Index('ix_farm_plots_ready', 'ready_at'),)


class FarmCoins(Base):
    __tablename__ = 'farm_coins'
    owner = Column(String(100), primary_key=True)
    balance = Column(Integer, nullable=False, default=0, server_default='0')
    updated_at = Column(DateTime, nullable=False, default=_utcnow)


class FarmCoinLedger(Base):
    __tablename__ = 'farm_coin_ledger'
    id = Column(Integer, primary_key=True, autoincrement=True)
    owner = Column(String(100), nullable=False)
    delta = Column(Integer, nullable=False)
    kind = Column(String(16), nullable=False)
    ref = Column(String(64))
    balance_after = Column(Integer, nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    __table_args__ = (Index('ix_farm_ledger_owner', 'owner', 'created_at'), {'sqlite_autoincrement': True})


class FarmWarehouse(Base):
    __tablename__ = 'farm_warehouse'
    owner = Column(String(100), primary_key=True)
    crop = Column(String(16), primary_key=True)
    quantity = Column(Integer, nullable=False, default=0, server_default='0')


class FarmItem(Base):
    __tablename__ = 'farm_items'
    owner = Column(String(100), primary_key=True)
    item_type = Column(String(16), primary_key=True)
    quantity = Column(Integer, nullable=False, default=0, server_default='0')


class FarmCropUnlock(Base):
    __tablename__ = 'farm_crop_unlocks'
    owner = Column(String(100), primary_key=True)
    crop = Column(String(16), primary_key=True)
    source = Column(String(8), nullable=False)
    free_seeds = Column(Integer, nullable=False, default=0, server_default='0')
    unlocked_at = Column(DateTime, nullable=False, default=_utcnow)


class FarmSteal(Base):
    __tablename__ = 'farm_steals'
    id = Column(Integer, primary_key=True, autoincrement=True)
    thief = Column(String(100), nullable=False)
    owner = Column(String(100), nullable=False)
    slot = Column(Integer, nullable=False)
    crop_seq = Column(Integer, nullable=False)
    crop = Column(String(16), nullable=False)
    amount = Column(Integer, nullable=False, default=1, server_default='1')
    day = Column(String(10), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    __table_args__ = (
        Index('uq_farm_steal', 'thief', 'owner', 'slot', 'crop_seq', unique=True),
        Index('ix_farm_steals_thief_day', 'thief', 'day'),
        {'sqlite_autoincrement': True},
    )


class FarmLog(Base):
    __tablename__ = 'farm_log'
    id = Column(Integer, primary_key=True, autoincrement=True)
    owner = Column(String(100), nullable=False)
    actor = Column(String(100), nullable=False)
    kind = Column(String(16), nullable=False)
    slot = Column(Integer)
    crop = Column(String(16))
    amount = Column(Integer, nullable=False, default=0, server_default='0')
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    __table_args__ = (Index('ix_farm_log_owner', 'owner', 'created_at'), {'sqlite_autoincrement': True})


class FarmDailyPrice(Base):
    __tablename__ = 'farm_daily_prices'
    day = Column(String(10), primary_key=True)
    crop = Column(String(16), primary_key=True)
    price = Column(Integer, nullable=False)
    is_hot = Column(Integer, nullable=False, default=0, server_default='0')


def init_farm_db():
    Base.metadata.create_all(engine)
    _migrate_columns()


def _migrate_columns():
    """Additive migration seam; MVP has no existing columns to migrate."""
    migrations = ()  # Future entries: (table, column, guarded ALTER TABLE SQL).
    with engine.begin() as conn:
        for table, column, ddl in migrations:
            columns = {r[1] for r in conn.execute(text(f'PRAGMA table_info({table})'))}
            if column not in columns:
                try:
                    conn.execute(text(ddl))
                except OperationalError as exc:
                    if 'duplicate column' not in str(exc).lower():
                        raise


@contextmanager
def _write_session():
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


class FarmError(ValueError):
    def __init__(self, code, message, status=400, **params):
        super().__init__(message)
        self.code, self.status, self.params = code, status, params


class InsufficientCoins(FarmError):
    def __init__(self, need, have):
        super().__init__('INSUFFICIENT_COINS', 'Not enough coins.', 402, need=need, have=have)


def ensure_coins_row(s, owner):
    s.execute(insert(FarmCoins).values(owner=owner, balance=0, updated_at=_utcnow()).prefix_with('OR IGNORE'))


def _change_coins(s, owner, amount, kind, ref, debit):
    if type(amount) is not int or not 0 <= amount <= _SQLITE_INT_MAX:
        raise ValueError('Coin amounts must be non-negative SQLite integers.')
    ensure_coins_row(s, owner)
    guard = FarmCoins.balance >= amount if debit else FarmCoins.balance <= _SQLITE_INT_MAX - amount
    delta = -amount if debit else amount
    result = s.execute(update(FarmCoins).where(FarmCoins.owner == owner, guard).values(
        balance=FarmCoins.balance + delta, updated_at=_utcnow()))
    if result.rowcount != 1:
        have = s.scalar(select(FarmCoins.balance).where(FarmCoins.owner == owner))
        if debit:
            raise InsufficientCoins(amount, have)
        raise ValueError('Coin balance would overflow.')
    balance = s.scalar(select(FarmCoins.balance).where(FarmCoins.owner == owner))
    s.execute(insert(FarmCoinLedger).values(owner=owner, delta=delta, kind=kind,
                                          ref=ref, balance_after=balance, created_at=_utcnow()))
    return balance


def _debit(s, owner, amount, kind, ref=None):
    return _change_coins(s, owner, amount, kind, ref, True)


def _credit(s, owner, amount, kind, ref=None):
    return _change_coins(s, owner, amount, kind, ref, False)


def ensure_prices(day, s=None):
    if s is None:
        with _write_session() as s:
            return ensure_prices(day, s)
    existing = {r.crop: {'price': r.price, 'is_hot': bool(r.is_hot)} for r in s.scalars(
        select(FarmDailyPrice).where(FarmDailyPrice.day == day))}
    if set(existing) == set(cfg.CROPS):
        return existing
    # A stable seed makes jitter and the hot crop agree across Python processes.
    seed = int(hashlib.sha1(day.encode('ascii')).hexdigest(), 16)
    slugs = list(cfg.CROPS)
    hot = slugs[seed % len(slugs)]
    rng = random.Random(seed)
    for slug, c in cfg.CROPS.items():
        factor = cfg.HOT_SALE_MULT if slug == hot else rng.uniform(*cfg.PRICE_JITTER)
        s.execute(insert(FarmDailyPrice).values(
            day=day, crop=slug, price=max(1, cfg._rhu(c['base_price'] * factor)),
            is_hot=int(slug == hot)).prefix_with('OR IGNORE'))
    return {r.crop: {'price': r.price, 'is_hot': bool(r.is_hot)} for r in s.scalars(
        select(FarmDailyPrice).where(FarmDailyPrice.day == day))}


def ensure_level_unlocks(owner, level, s=None):
    if s is None:
        with _write_session() as s:
            return ensure_level_unlocks(owner, level, s)
    for slug, c in cfg.CROPS.items():
        if c['unlock_level'] is not None and level >= c['unlock_level']:
            s.execute(insert(FarmCropUnlock).values(
                owner=owner, crop=slug, source='level', free_seeds=int(slug == 'durian'),
                unlocked_at=_utcnow()).prefix_with('OR IGNORE'))


def _level(owner):
    return xp_db.level_for(xp_db.get_xp(owner))['level']


def _prepare(s, owner, level, day):
    ensure_coins_row(s, owner)
    for slot in range(cfg.START_PLOTS):
        s.execute(insert(FarmPlot).values(owner=owner, slot=slot, updated_at=_utcnow()).prefix_with('OR IGNORE'))
    ensure_level_unlocks(owner, level, s)
    return ensure_prices(day, s)


def _iso(value):
    return value.isoformat() + 'Z' if value else None


def _plot_dict(row, now):
    ready = row.next_fruit_at if row.crop == 'durian' else row.ready_at
    protected = ready + timedelta(minutes=cfg.PROTECT_MINUTES) if ready else None
    data = {key: getattr(row, key) for key in (
        'slot', 'crop', 'yield_total', 'yield_left', 'crop_seq', 'fertilizer_used')}
    data.update({key: _iso(getattr(row, key)) for key in ('planted_at', 'ready_at', 'wither_at')})
    data.update(state='empty' if not row.crop else ('ripe' if ready and ready <= now else 'growing'),
                protected_until=_iso(protected),
                seconds_to_ready=max(0, math.ceil((ready - now).total_seconds())) if ready else 0,
                seconds_to_wither=max(0, math.ceil((row.wither_at - now).total_seconds())) if row.wither_at else 0)
    if row.crop == 'durian':
        data['durian'] = {'fruits_taken': row.fruits_taken, 'next_fruit_at': _iso(ready),
                          'cycle_ready': bool(ready and ready <= now)}
    return data


def _warehouse_count(s, owner):
    return s.scalar(select(func.coalesce(func.sum(FarmWarehouse.quantity), 0)).where(FarmWarehouse.owner == owner))


def _me_snapshot(s, owner, level, day):
    unlocks = list(s.scalars(select(FarmCropUnlock).where(FarmCropUnlock.owner == owner)))
    unlocked = {'carrot', *(r.crop for r in unlocks)}
    now = _utcnow()
    return {
        'plots': [_plot_dict(r, now) for r in s.scalars(select(FarmPlot).where(
            FarmPlot.owner == owner).order_by(FarmPlot.slot))],
        'coins': s.scalar(select(FarmCoins.balance).where(FarmCoins.owner == owner)),
        'level': level, 'warehouse_count': _warehouse_count(s, owner), 'warehouse_cap': cfg.WAREHOUSE_CAP,
        'unlocked': [slug for slug in cfg.CROPS if slug in unlocked],
        'free_seeds': {'durian': next((r.free_seeds for r in unlocks if r.crop == 'durian'), 0)},
        'items': {'fertilizer': s.scalar(select(FarmItem.quantity).where(
            FarmItem.owner == owner, FarmItem.item_type == 'fertilizer')) or 0},
        'steals_today': s.scalar(select(func.count()).select_from(FarmSteal).where(
            FarmSteal.thief == owner, FarmSteal.day == day)),
        'steal_cap': cfg.STEAL_DAILY_CAP, 'today': day,
    }


def get_me(owner):
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        return _me_snapshot(s, owner, level, day)


def get_shop(owner):
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        prices = _prepare(s, owner, level, day)
        unlocked = {'carrot', *s.scalars(select(FarmCropUnlock.crop).where(FarmCropUnlock.owner == owner))}
        planted = dict(s.execute(select(FarmPlot.crop, func.count()).where(
            FarmPlot.owner == owner, FarmPlot.crop.isnot(None)).group_by(FarmPlot.crop)).all())
        categories = {key: [] for key in cfg.SHOP_CATEGORIES}
        for slug, c in cfg.CROPS.items():
            item = {key: c[key] for key in ('slug', 'category', 'zh', 'en', 'hours', 'yield', 'base_price', 'seed', 'unlock_level')}
            item.update(today_price=prices[slug]['price'], is_hot=prices[slug]['is_hot'],
                        unlock_price=c['unlock'], unlocked=slug in unlocked,
                        planted_now=planted.get(slug, 0),
                        limit=cfg.DURIAN_LIMIT if slug == 'durian' else cfg.SAME_CROP_LIMIT)
            categories[c['category']].append(item)
        next_slot = s.scalar(select(func.count()).select_from(FarmPlot).where(FarmPlot.owner == owner))
        categories['items'].extend([
            {'slug': 'fertilizer', 'category': 'items', **cfg.FERTILIZER},
            {'slug': 'plot', 'next_slot': next_slot if next_slot < cfg.MAX_PLOTS else None,
             'price': cfg.PLOT_PRICES.get(next_slot)},
        ])
        return {'categories': [{'key': key, 'items': items} for key, items in categories.items()], 'prices_day': day}


def get_warehouse(owner):
    day = today_key()
    with _write_session() as s:
        prices = ensure_prices(day, s)
        items = [{'crop': r.crop, 'quantity': r.quantity, 'today_price': prices[r.crop]['price'],
                  'is_hot': prices[r.crop]['is_hot']} for r in s.scalars(select(FarmWarehouse).where(
                      FarmWarehouse.owner == owner, FarmWarehouse.quantity > 0).order_by(FarmWarehouse.crop))]
        return {'items': items, 'total': sum(r['quantity'] for r in items), 'cap': cfg.WAREHOUSE_CAP}


def buy_plot(owner):
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        slot = s.scalar(select(func.count()).select_from(FarmPlot).where(FarmPlot.owner == owner))
        if slot >= cfg.MAX_PLOTS:
            raise FarmError('MAX_PLOTS', 'All plots are already unlocked.')
        cost = cfg.PLOT_PRICES[slot]
        _debit(s, owner, cost, 'buy_plot', str(slot))
        result = s.execute(insert(FarmPlot).values(owner=owner, slot=slot, updated_at=_utcnow()).prefix_with('OR IGNORE'))
        if result.rowcount != 1:
            raise FarmError('MAX_PLOTS', 'Plot is already unlocked.')
        return {**_me_snapshot(s, owner, level, day), 'bought': {'item_type': 'plot', 'slot': slot}, 'cost': cost}


def unlock_crop(owner, slug):
    c = cfg.crop(slug)
    if c is None:
        raise FarmError('BAD_ITEM', 'Unknown crop.')
    if c['unlock_level'] is not None:
        raise FarmError('LEVEL_ONLY_CROP', 'This crop unlocks by platform level.', 403)
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        if slug == 'carrot' or s.get(FarmCropUnlock, (owner, slug)) is not None:
            raise FarmError('ALREADY_UNLOCKED', 'This crop is already unlocked.')
        _debit(s, owner, c['unlock'], 'unlock_crop', slug)
        result = s.execute(insert(FarmCropUnlock).values(owner=owner, crop=slug, source='coins',
            free_seeds=0, unlocked_at=_utcnow()).prefix_with('OR IGNORE'))
        if result.rowcount != 1:
            raise FarmError('ALREADY_UNLOCKED', 'This crop is already unlocked.')
        return {**_me_snapshot(s, owner, level, day), 'bought': {'item_type': 'unlock', 'crop': slug}, 'cost': c['unlock']}


def buy_fertilizer(owner, quantity=1):
    if type(quantity) is not int or not 1 <= quantity <= _SQLITE_INT_MAX // cfg.FERTILIZER['price']:
        raise FarmError('BAD_ITEM', 'Quantity must be a positive integer.')
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        cost = cfg.FERTILIZER['price'] * quantity
        _debit(s, owner, cost, 'buy_fertilizer', 'fertilizer')
        s.execute(insert(FarmItem).values(owner=owner, item_type='fertilizer', quantity=0).prefix_with('OR IGNORE'))
        result = s.execute(update(FarmItem).where(FarmItem.owner == owner,
            FarmItem.item_type == 'fertilizer', FarmItem.quantity <= _SQLITE_INT_MAX - quantity).values(
                quantity=FarmItem.quantity + quantity))
        if result.rowcount != 1:
            raise FarmError('BAD_ITEM', 'Item quantity would overflow.')
        return {**_me_snapshot(s, owner, level, day), 'bought': {'item_type': 'fertilizer', 'quantity': quantity}, 'cost': cost}
