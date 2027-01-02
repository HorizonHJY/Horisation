"""Farm schema, economy and crop transitions. Writes use BEGIN IMMEDIATE.

The SQLite writer lock is acquired *before* reading balances, plot counts or
unlocks. Conditional UPDATEs and ledger inserts commit or roll back together.
Days use Chicago; timestamps are naive UTC, like pet_db and xp_db.
"""

from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import random

from sqlalchemy import Column, DateTime, Index, Integer, String, Text, create_engine, delete, event, func, select, text, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import declarative_base, sessionmaker

from Backend.Controller import farm_config as cfg, market_db, moderation_db, xp_db
from Backend.Service.ai.service import BUSINESS_TZ, today_key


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
    # Unused since the ripe reminder was removed (2026-12-25); kept, not dropped.
    notified_ready_seq = Column(Integer, nullable=False, default=0, server_default='0')
    # Level in cfg.SOILS. It belongs to the land, not to the crop on it.
    soil = Column(Integer, nullable=False, default=0, server_default='0')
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


class FarmHelp(Base):
    """Who has helped the crop now on a plot. Rows of an earlier crop go with the next help there."""
    __tablename__ = 'farm_helps'
    owner = Column(String(100), primary_key=True)
    slot = Column(Integer, primary_key=True)
    crop_seq = Column(Integer, primary_key=True)
    helper = Column(String(100), primary_key=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)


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


class FarmPurchase(Base):
    """One row per completed purchase, keyed by the number the page gave it.
    Written in the purchase's own transaction, so it exists exactly when the
    coins were taken; a repeat of that number is answered from here."""
    __tablename__ = 'farm_purchases'
    owner = Column(String(100), primary_key=True)
    token = Column(String(64), primary_key=True)
    item = Column(String(64), nullable=False)    # 'plot' / 'unlock:<crop>' / 'fertilizer:<n>'
    bought = Column(Text, nullable=False)        # JSON, as first returned
    cost = Column(Integer, nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)


class FarmDailyPrice(Base):
    __tablename__ = 'farm_daily_prices'
    day = Column(String(10), primary_key=True)
    crop = Column(String(16), primary_key=True)
    price = Column(Integer, nullable=False)
    is_hot = Column(Integer, nullable=False, default=0, server_default='0')


def init_farm_db():
    try:
        Base.metadata.create_all(engine)
    except OperationalError as exc:
        # Several workers start at once: another one created the new table
        # between our check and our CREATE. Look again; it is there now.
        if 'already exists' not in str(exc):
            raise
        Base.metadata.create_all(engine)
    _migrate_columns()


def _migrate_columns():
    """Columns added after a table first shipped. Additive; changes no row."""
    migrations = (
        ('farm_plots', 'soil', 'ALTER TABLE farm_plots ADD COLUMN soil INTEGER NOT NULL DEFAULT 0'),
    )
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


def daily_prices(day):
    """Pure Chicago-day prices; keep crop order and hot-crop RNG consumption stable."""
    seed = int(hashlib.sha1(day.encode('ascii')).hexdigest(), 16)
    slugs = list(cfg.CROPS)
    hot = slugs[seed % len(slugs)]
    rng = random.Random(seed)
    prices = {}
    for slug, c in cfg.CROPS.items():
        factor = cfg.HOT_SALE_MULT if slug == hot else rng.uniform(*cfg.PRICE_JITTER)
        prices[slug] = {'price': max(1, cfg._rhu(c['base_price'] * factor)), 'is_hot': slug == hot}
    return prices


def _stored_prices(s, day):
    return {r.crop: {'price': r.price, 'is_hot': bool(r.is_hot)} for r in s.scalars(
        select(FarmDailyPrice).where(FarmDailyPrice.day == day))}


def get_price_board():
    """Today and yesterday. Stored rows win, as in the shop, a sale and the
    history; missing ones are computed, not written."""
    day = today_key()
    previous = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    with Session() as s:
        prices, prev_prices = ({**daily_prices(key), **_stored_prices(s, key)} for key in (day, previous))
    return {'day': day, 'items': [
        {'slug': slug, 'zh': c['zh'], 'en': c['en'], 'category': c['category'],
         **prices[slug], 'prev_price': prev_prices[slug]['price']}
        for slug, c in cfg.CROPS.items()]}


def get_price_history(slug, days):
    """One crop's daily price, oldest first, ending today. Read-only.

    The series starts on the first day any price was stored: before that there
    was no farm, so it may hold fewer than `days` points, but always today.

    Stored rows win; a day nobody opened the farm has no row and is computed
    with the same pure function that would have written it. The range always
    ends at the server's Chicago day, so no caller can ask for a later one.
    """
    if cfg.crop(slug) is None:
        raise FarmError('UNKNOWN_CROP', 'Unknown crop.')
    if days not in cfg.PRICE_HISTORY_DAYS:
        raise FarmError('BAD_RANGE', 'Choose a 7 or 30 day range.')
    today = today_key()
    last = date.fromisoformat(today)
    keys = [(last - timedelta(days=back)).isoformat() for back in range(days - 1, -1, -1)]
    with Session() as s:
        first = s.scalar(select(func.min(FarmDailyPrice.day)).where(FarmDailyPrice.day <= today)) or today
        keys = [key for key in keys if key >= first]
        stored = dict(s.execute(select(FarmDailyPrice.day, FarmDailyPrice.price).where(
            FarmDailyPrice.day.between(keys[0], today), FarmDailyPrice.crop == slug)).all())
    return {'crop': slug, 'days': days, 'today': today, 'points': [
        {'day': key, 'price': stored[key] if key in stored else daily_prices(key)[slug]['price']}
        for key in keys]}


def ensure_prices(day, s=None):
    if s is None:
        with _write_session() as s:
            return ensure_prices(day, s)
    existing = _stored_prices(s, day)
    if set(existing) == set(cfg.CROPS):
        return existing
    for slug, price in daily_prices(day).items():
        s.execute(insert(FarmDailyPrice).values(
            day=day, crop=slug, price=price['price'],
            is_hot=int(price['is_hot'])).prefix_with('OR IGNORE'))
    return _stored_prices(s, day)


def ensure_level_unlocks(owner, level, s=None):
    if s is None:
        with _write_session() as s:
            return ensure_level_unlocks(owner, level, s)
    for slug, c in cfg.CROPS.items():
        if c['unlock_level'] is not None and level >= c['unlock_level']:
            s.execute(insert(FarmCropUnlock).values(
                owner=owner, crop=slug, source='level', free_seeds=int(slug == 'durian'),
                unlocked_at=_utcnow()).prefix_with('OR IGNORE'))


def _progress(owner):
    return xp_db.level_for(xp_db.get_xp(owner))


def _level(owner):
    return _progress(owner)['level']


def _prepare(s, owner, level, day):
    ensure_coins_row(s, owner)
    slots = [*range(cfg.START_PLOTS), *(slot for slot, pit in cfg.TREE_PITS.items() if level >= pit['level'])]
    for slot in slots:
        s.execute(insert(FarmPlot).values(owner=owner, slot=slot, updated_at=_utcnow()).prefix_with('OR IGNORE'))
    ensure_level_unlocks(owner, level, s)
    return ensure_prices(day, s)


def _iso(value):
    return value.isoformat() + 'Z' if value else None


def _ready(row):
    return row.next_fruit_at if row.crop == 'durian' else row.ready_at


def plot_state(row, now):
    """Pure state projection, including expired crops before settlement."""
    if not row.crop:
        return 'empty'
    ready = _ready(row)
    if row.crop == 'durian':
        missed = _missed_cycles(row, now)
        if row.fruits_taken + missed >= cfg.CROPS['durian']['fruit_cycles']:
            return 'withered_cleared'
        ready = ready + timedelta(hours=cfg.CROPS['durian']['fruit_every_hours'] * missed) if ready else None
    elif row.wither_at and row.wither_at <= now:
        return 'withered_cleared'
    return 'ripe' if ready and ready <= now else 'growing'


def _missed_cycles(row, now):
    if not row.next_fruit_at or now < row.next_fruit_at + timedelta(hours=cfg.WITHER_HOURS):
        return 0
    period = timedelta(hours=cfg.CROPS['durian']['fruit_every_hours'])
    return min(cfg.CROPS['durian']['fruit_cycles'] - row.fruits_taken,
               1 + (now - row.next_fruit_at - timedelta(hours=cfg.WITHER_HOURS)) // period)


def _clear_values(now):
    """An empty plot. `soil` stays: it is the land's, and it was paid for."""
    return dict(crop=None, planted_at=None, ready_at=None, wither_at=None,
                yield_total=0, yield_left=0, fertilizer_used=0, fruits_taken=0,
                next_fruit_at=None, updated_at=now)


def _settle(s, row, now):
    """Discard expired produce; advance abandoned trees in at most seven steps."""
    while row.crop:
        if row.crop == 'durian':
            if not _missed_cycles(row, now):
                break
            _advance_durian(s, row, now)
        elif row.wither_at and row.wither_at <= now:
            changed = s.execute(update(FarmPlot).where(
                FarmPlot.owner == row.owner, FarmPlot.slot == row.slot,
                FarmPlot.crop_seq == row.crop_seq, FarmPlot.crop.isnot(None),
                FarmPlot.wither_at <= now).values(**_clear_values(now)))
            if changed.rowcount != 1:
                s.refresh(row)
                break
        else:
            break
        s.refresh(row)
    return row


def _settle_owner(s, owner, now):
    return [_settle(s, row, now) for row in s.scalars(select(FarmPlot).where(
        FarmPlot.owner == owner).order_by(FarmPlot.slot))]


def _advance_durian(s, row, now):
    values = _clear_values(now) if row.fruits_taken + 1 >= cfg.CROPS['durian']['fruit_cycles'] else dict(
        fruits_taken=row.fruits_taken + 1, next_fruit_at=row.next_fruit_at + timedelta(
            hours=cfg.CROPS['durian']['fruit_every_hours']), yield_left=row.yield_total,
        fertilizer_used=0, updated_at=now)
    changed = s.execute(update(FarmPlot).where(
        FarmPlot.owner == row.owner, FarmPlot.slot == row.slot,
        FarmPlot.crop_seq == row.crop_seq, FarmPlot.crop == 'durian',
        FarmPlot.yield_left == row.yield_left, FarmPlot.next_fruit_at == row.next_fruit_at,
        FarmPlot.next_fruit_at <= now,
    ).values(**values, crop_seq=FarmPlot.crop_seq + 1))
    if changed.rowcount != 1:
        raise FarmError('ALREADY_HARVESTED', 'This fruit cycle has already changed.', 409)


def _plot_dict(row, now):
    ready = row.next_fruit_at if row.crop == 'durian' else row.ready_at
    protected = ready + timedelta(minutes=cfg.PROTECT_MINUTES) if ready else None
    data = {key: getattr(row, key) for key in (
        'slot', 'soil', 'crop', 'yield_total', 'yield_left', 'crop_seq', 'fertilizer_used')}
    data['kind'] = 'tree' if row.slot in cfg.TREE_PITS else 'field'
    data.update({key: _iso(getattr(row, key)) for key in ('planted_at', 'ready_at', 'wither_at')})
    data.update(state=plot_state(row, now),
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
        'plots': [_plot_dict(r, now) for r in _settle_owner(s, owner, now)],
        'coins': s.scalar(select(FarmCoins.balance).where(FarmCoins.owner == owner)),
        'level': level, 'warehouse_count': _warehouse_count(s, owner), 'warehouse_cap': cfg.WAREHOUSE_CAP,
        'unlocked': [slug for slug in cfg.CROPS if slug in unlocked],
        'free_seeds': {'durian': next((r.free_seeds for r in unlocks if r.crop == 'durian'), 0)},
        'items': {'fertilizer': s.scalar(select(FarmItem.quantity).where(
            FarmItem.owner == owner, FarmItem.item_type == 'fertilizer')) or 0},
        'today': day,
        'tree_pits': [{'slot': slot, 'level': pit['level'], 'crops': list(pit['crops']), 'unlocked': level >= pit['level']}
                      for slot, pit in cfg.TREE_PITS.items()],
        'soils': cfg.SOILS,
    }


def get_me(owner):
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        return _me_snapshot(s, owner, level, day)


def get_shop(owner):
    day, progress = today_key(), _progress(owner)
    level = progress['level']
    with _write_session() as s:
        prices = _prepare(s, owner, level, day)
        unlocked = {'carrot', *s.scalars(select(FarmCropUnlock.crop).where(FarmCropUnlock.owner == owner))}
        _settle_owner(s, owner, _utcnow())
        planted = dict(s.execute(select(FarmPlot.crop, func.count()).where(
            FarmPlot.owner == owner, FarmPlot.crop.isnot(None)).group_by(FarmPlot.crop)).all())
        categories = {key: [] for key in cfg.SHOP_CATEGORIES}
        for slug, c in cfg.CROPS.items():
            item = {key: c[key] for key in ('slug', 'category', 'zh', 'en', 'hours', 'yield', 'base_price', 'seed', 'unlock_level')}
            item.update(today_price=prices[slug]['price'], is_hot=prices[slug]['is_hot'],
                        unlock_price=c['unlock'], unlocked=slug in unlocked,
                        planted_now=planted.get(slug, 0), limit=None, tree=slug in cfg.TREE_CROPS)
            categories[c['category']].append(item)
        next_slot = _field_count(s, owner)
        categories['items'].extend([
            {'slug': 'fertilizer', 'category': 'items', **cfg.FERTILIZER},
            {'slug': 'plot', 'next_slot': next_slot if next_slot < cfg.MAX_PLOTS else None,
             'price': cfg.PLOT_PRICES.get(next_slot)},
        ])
        return {'categories': [{'key': key, 'items': items} for key, items in categories.items()], 'prices_day': day,
                'progress': progress, 'levels': xp_db.level_table(), 'xp_sources': xp_db.xp_sources()}


def get_warehouse(owner):
    day = today_key()
    with _write_session() as s:
        prices = ensure_prices(day, s)
        items = [{'crop': r.crop, 'quantity': r.quantity, 'today_price': prices[r.crop]['price'],
                  'is_hot': prices[r.crop]['is_hot']} for r in s.scalars(select(FarmWarehouse).where(
                      FarmWarehouse.owner == owner, FarmWarehouse.quantity > 0).order_by(FarmWarehouse.crop))]
        return {'items': items, 'total': sum(r['quantity'] for r in items), 'cap': cfg.WAREHOUSE_CAP}


def sell(owner, items):
    if not isinstance(items, list) or not items:
        raise FarmError('BAD_ITEMS', 'Expected a non-empty list of crops.')
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise FarmError('BAD_ITEMS', 'Each sale must be a crop and quantity.')
        crop, quantity = item.get('crop'), item.get('quantity')
        if (cfg.crop(crop) is None or crop in seen or type(quantity) is not int
                or not 1 <= quantity <= _SQLITE_INT_MAX):
            raise FarmError('BAD_ITEMS', 'Use unique known crops and positive integer quantities.')
        seen.add(crop)
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        prices = _prepare(s, owner, level, day)
        sold = []
        for item in items:
            crop, quantity = item['crop'], item['quantity']
            changed = s.execute(update(FarmWarehouse).where(
                FarmWarehouse.owner == owner, FarmWarehouse.crop == crop,
                FarmWarehouse.quantity >= quantity).values(quantity=FarmWarehouse.quantity - quantity))
            if changed.rowcount != 1:
                have = s.scalar(select(FarmWarehouse.quantity).where(
                    FarmWarehouse.owner == owner, FarmWarehouse.crop == crop)) or 0
                raise FarmError('NOT_ENOUGH_STOCK', 'Not enough produce in your warehouse.', crop=crop, have=have)
            price = prices[crop]['price']
            coins = quantity * price
            _credit(s, owner, coins, 'sell', crop)
            sold.append({'crop': crop, 'quantity': quantity, 'unit_price': price, 'coins': coins})
        s.execute(delete(FarmWarehouse).where(FarmWarehouse.owner == owner, FarmWarehouse.quantity == 0))
        return {**_me_snapshot(s, owner, level, day), 'sold': sold,
                'coins_gained': sum(item['coins'] for item in sold)}


def _field_count(s, owner):
    """Plots of the field itself; tree pits are rows too and are not for sale."""
    return s.scalar(select(func.count()).select_from(FarmPlot).where(
        FarmPlot.owner == owner, FarmPlot.slot < cfg.MAX_PLOTS))


def _purchase(owner, token, item, run):
    """Check the number, take the coins, deliver and record: one transaction.

    BEGIN IMMEDIATE serializes two copies of one request, so the second always
    finds the first's row. A refused purchase rolls back whole and leaves no
    row: its number can be tried again."""
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        done = s.get(FarmPurchase, (owner, token)) if token is not None else None
        if done is not None:
            if done.item != item:
                raise FarmError('PURCHASE_TOKEN_REUSED', 'This purchase number was used for another item.', 409)
            bought, cost = json.loads(done.bought), done.cost
        else:
            bought, cost = run(s)
            if token is not None:
                s.execute(insert(FarmPurchase).values(owner=owner, token=token, item=item,
                          bought=json.dumps(bought), cost=cost, created_at=_utcnow()))
        return {**_me_snapshot(s, owner, level, day), 'bought': bought, 'cost': cost, 'replayed': done is not None}


def buy_plot(owner, token=None):
    def run(s):
        slot = _field_count(s, owner)
        if slot >= cfg.MAX_PLOTS:
            raise FarmError('MAX_PLOTS', 'All plots are already unlocked.')
        cost = cfg.PLOT_PRICES[slot]
        _debit(s, owner, cost, 'buy_plot', str(slot))
        result = s.execute(insert(FarmPlot).values(owner=owner, slot=slot, updated_at=_utcnow()).prefix_with('OR IGNORE'))
        if result.rowcount != 1:
            raise FarmError('MAX_PLOTS', 'Plot is already unlocked.')
        return {'item_type': 'plot', 'slot': slot}, cost
    return _purchase(owner, token, 'plot', run)


def unlock_crop(owner, slug, token=None):
    c = cfg.crop(slug)
    if c is None:
        raise FarmError('BAD_ITEM', 'Unknown crop.')
    if c['unlock_level'] is not None:
        raise FarmError('LEVEL_ONLY_CROP', 'This crop unlocks by platform level.', 403)

    def run(s):
        if slug == 'carrot' or s.get(FarmCropUnlock, (owner, slug)) is not None:
            raise FarmError('ALREADY_UNLOCKED', 'This crop is already unlocked.')
        _debit(s, owner, c['unlock'], 'unlock_crop', slug)
        result = s.execute(insert(FarmCropUnlock).values(owner=owner, crop=slug, source='coins',
            free_seeds=0, unlocked_at=_utcnow()).prefix_with('OR IGNORE'))
        if result.rowcount != 1:
            raise FarmError('ALREADY_UNLOCKED', 'This crop is already unlocked.')
        return {'item_type': 'unlock', 'crop': slug}, c['unlock']
    return _purchase(owner, token, f'unlock:{slug}', run)


def buy_fertilizer(owner, quantity=1, token=None):
    if type(quantity) is not int or not 1 <= quantity <= _SQLITE_INT_MAX // cfg.FERTILIZER['price']:
        raise FarmError('BAD_ITEM', 'Quantity must be a positive integer.')

    def run(s):
        cost = cfg.FERTILIZER['price'] * quantity
        _debit(s, owner, cost, 'buy_fertilizer', 'fertilizer')
        s.execute(insert(FarmItem).values(owner=owner, item_type='fertilizer', quantity=0).prefix_with('OR IGNORE'))
        result = s.execute(update(FarmItem).where(FarmItem.owner == owner,
            FarmItem.item_type == 'fertilizer', FarmItem.quantity <= _SQLITE_INT_MAX - quantity).values(
                quantity=FarmItem.quantity + quantity))
        if result.rowcount != 1:
            raise FarmError('BAD_ITEM', 'Item quantity would overflow.')
        return {'item_type': 'fertilizer', 'quantity': quantity}, cost
    return _purchase(owner, token, f'fertilizer:{quantity}', run)


def upgrade_plot(owner, slot, soil):
    """Raise one field plot by one soil level. `soil` is the level the page shows:
    a repeated tap still names the old one, so it is refused and never charged.
    A growing crop keeps its yield and times; `plant` reads the level."""
    _validate_slot(slot)
    if slot in cfg.TREE_PITS:
        raise FarmError('PIT_NO_SOIL', 'A tree pit cannot be upgraded.')
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        row = _get_plot(s, owner, slot, now)
        if type(soil) is not int or row.soil != soil:
            raise FarmError('PLOT_CHANGED', 'This plot has changed. Your farm has been refreshed.', 409)
        if soil + 1 >= len(cfg.SOILS):
            raise FarmError('SOIL_MAX', 'This plot already has the best soil.')
        missing = cfg.MAX_PLOTS - _field_count(s, owner)
        if missing:
            raise FarmError('NEED_ALL_PLOTS', 'Buy every field plot first.', n=missing)
        cost = cfg.SOILS[soil + 1]['price']
        _debit(s, owner, cost, 'upgrade_plot', f'{slot}:{soil + 1}')
        changed = s.execute(update(FarmPlot).where(
            FarmPlot.owner == owner, FarmPlot.slot == slot, FarmPlot.soil == soil,
        ).values(soil=soil + 1, updated_at=now))
        if changed.rowcount != 1:
            raise FarmError('PLOT_CHANGED', 'This plot has changed. Your farm has been refreshed.', 409)
        return {**_me_snapshot(s, owner, level, day), 'upgraded': {'slot': slot, 'soil': soil + 1}, 'cost': cost}


def _validate_slot(slot):
    if type(slot) is not int or not (0 <= slot < cfg.MAX_PLOTS or slot in cfg.TREE_PITS):
        raise FarmError('BAD_SLOT', 'Slot must be a field plot from 0 to 11 or a tree pit.')


def _get_plot(s, owner, slot, now):
    row = s.get(FarmPlot, (owner, slot))
    if row is None:
        raise FarmError('PLOT_LOCKED', 'This plot has not been bought.', 404)
    return _settle(s, row, now)


def _plant(s, owner, level, row, slug, now):
    """Sow one settled, empty plot and pay for its seed. What it refuses, it refuses
    before anything is written for this plot."""
    c = cfg.CROPS[slug]
    unlocked = s.get(FarmCropUnlock, (owner, slug))
    if (c['unlock_level'] and level < c['unlock_level']) or (slug != 'carrot' and unlocked is None):
        raise FarmError('CROP_LOCKED', 'This crop is not unlocked.', 403)
    pit = cfg.TREE_PITS.get(row.slot)
    if pit is None and slug in cfg.TREE_CROPS:
        raise FarmError('TREE_NEEDS_PIT', 'Trees grow in a tree pit, not in the field.')
    if pit is not None and slug not in pit['crops']:
        raise FarmError('PIT_WRONG_CROP', 'This pit is for another tree.')
    if slug == 'durian' and unlocked.free_seeds > 0:
        used = s.execute(update(FarmCropUnlock).where(
            FarmCropUnlock.owner == owner, FarmCropUnlock.crop == slug,
            FarmCropUnlock.free_seeds > 0).values(free_seeds=FarmCropUnlock.free_seeds - 1))
        if used.rowcount != 1:
            raise FarmError('CROP_LOCKED', 'Free sapling is unavailable.', 403)
        _debit(s, owner, 0, 'buy_seed', 'durian:free')
    else:
        _debit(s, owner, c['seed'], 'buy_seed', slug)
    first_carrot = slug == 'carrot' and s.scalar(select(FarmPlot.slot).where(
        FarmPlot.owner == owner, FarmPlot.crop_seq != 0).limit(1)) is None
    soil = cfg.SOILS[row.soil]
    ready = now + (timedelta(seconds=60) if first_carrot else _grow_time(slug, row.soil))
    total = c['yield'] + soil['bonus']
    changed = s.execute(update(FarmPlot).where(
        FarmPlot.owner == owner, FarmPlot.slot == row.slot, FarmPlot.crop.is_(None),
        FarmPlot.crop_seq == row.crop_seq).values(
            crop=slug, planted_at=now, ready_at=ready,
            wither_at=None if slug == 'durian' else ready + timedelta(hours=cfg.WITHER_HOURS),
            yield_total=total, yield_left=total, crop_seq=FarmPlot.crop_seq + 1,
            fertilizer_used=0, fruits_taken=0, next_fruit_at=ready if slug == 'durian' else None,
            updated_at=now))
    if changed.rowcount != 1:
        raise FarmError('PLOT_NOT_EMPTY', 'This plot was just planted.')
    s.refresh(row)


def plant(owner, slot, slug):
    _validate_slot(slot)
    if cfg.crop(slug) is None:
        raise FarmError('UNKNOWN_CROP', 'Unknown crop.')
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        _settle_owner(s, owner, now)
        row = _get_plot(s, owner, slot, now)
        if row.crop:
            raise FarmError('PLOT_NOT_EMPTY', 'Harvest this plot first.')
        _plant(s, owner, level, row, slug, now)
        return {**_me_snapshot(s, owner, level, day), 'planted': _plot_dict(row, now)}


def plant_all(owner):
    """The field crop sown last (carrot for a new farm) on every empty field plot,
    in slot order, in one transaction.

    Every plot pays and grows as a single planting would. Coins that run out end
    it; the plots left are reported. A repeated call finds nothing empty, so it
    cannot pay twice.
    """
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        empty = [row for row in _settle_owner(s, owner, now) if not row.crop and row.slot not in cfg.TREE_PITS]
        if not empty:
            raise FarmError('PLOT_NOT_EMPTY', 'Harvest this plot first.')
        # Every sowing leaves a ledger row, a free carrot included.
        slug = s.scalar(select(FarmCoinLedger.ref).where(
            FarmCoinLedger.owner == owner, FarmCoinLedger.kind == 'buy_seed',
            FarmCoinLedger.ref.in_(set(cfg.CROPS) - cfg.TREE_CROPS)).order_by(FarmCoinLedger.id.desc()).limit(1)) or 'carrot'
        planted = []
        for row in empty:
            try:
                _plant(s, owner, level, row, slug, now)
            except InsufficientCoins:
                if not planted:
                    raise
                break
            planted.append(row.slot)
        return {**_me_snapshot(s, owner, level, day), 'crop': slug, 'planted': planted,
                'cost': len(planted) * cfg.CROPS[slug]['seed'],
                'skipped': [{'slot': row.slot, 'code': 'INSUFFICIENT_COINS'} for row in empty[len(planted):]]}


def _add_to_warehouse(s, owner, slug, quantity):
    space = cfg.WAREHOUSE_CAP - _warehouse_count(s, owner)
    if quantity > space:
        raise FarmError('WAREHOUSE_FULL', 'Sell produce to make room.', 409, space=space)
    statement = insert(FarmWarehouse).values(owner=owner, crop=slug, quantity=quantity)
    changed = s.execute(statement.on_conflict_do_update(
        index_elements=['owner', 'crop'], set_={'quantity': FarmWarehouse.quantity + quantity},
        where=FarmWarehouse.quantity <= cfg.WAREHOUSE_CAP - quantity))
    if changed.rowcount != 1:
        raise FarmError('WAREHOUSE_FULL', 'Sell produce to make room.', 409, space=space)


def _collect(s, row, now):
    """Move one ripe plot's remaining yield to its owner's warehouse; the plot is
    cleared, or a durian starts its next cycle. The caller has settled the row
    and checked that it is ripe."""
    slug, gained = row.crop, row.yield_left
    _add_to_warehouse(s, row.owner, slug, gained)
    if slug == 'durian':
        _advance_durian(s, row, now)
    else:
        changed = s.execute(update(FarmPlot).where(
            FarmPlot.owner == row.owner, FarmPlot.slot == row.slot, FarmPlot.crop_seq == row.crop_seq,
            FarmPlot.crop == slug, FarmPlot.ready_at <= now, FarmPlot.wither_at > now,
            FarmPlot.yield_left == gained).values(**_clear_values(now)))
        if changed.rowcount != 1:
            raise FarmError('ALREADY_HARVESTED', 'This plot has already changed.', 409)
    return slug, gained


def harvest(owner, slot):
    _validate_slot(slot)
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        row = _get_plot(s, owner, slot, now)
        if not row.crop:
            raise FarmError('PLOT_EMPTY', 'There is no crop on this plot.')
        if plot_state(row, now) != 'ripe':
            raise FarmError('NOT_RIPE', 'The crop is still growing.')
        slug, gained = _collect(s, row, now)
        return {**_me_snapshot(s, owner, level, day), 'gained': gained, 'crop': slug}


def harvest_all(owner):
    """Every ripe plot once, in slot order, in one transaction.

    A plot that does not fit in the warehouse is left alone and reported, as a
    single harvest would; a smaller one after it may still fit.
    """
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        ripe = [row for row in _settle_owner(s, owner, now) if plot_state(row, now) == 'ripe']
        if not ripe:
            raise FarmError('NOTHING_RIPE', 'Nothing is ripe yet.')
        harvested, skipped, full = [], [], None
        for row in ripe:
            slot = row.slot
            try:
                slug, gained = _collect(s, row, now)
            except FarmError as exc:
                # Raised before anything is written for this plot. Any other
                # error rolls the whole batch back.
                if exc.code != 'WAREHOUSE_FULL':
                    raise
                full = exc
                skipped.append({'slot': slot, 'code': exc.code})
            else:
                harvested.append({'slot': slot, 'crop': slug, 'gained': gained})
        if not harvested:
            raise full
        return {**_me_snapshot(s, owner, level, day), 'harvested': harvested, 'skipped': skipped,
                'gained': sum(plot['gained'] for plot in harvested)}


def uproot(owner, slot, crop_seq):
    """Clear a growing crop. Nothing is refunded and no ledger row is written."""
    _validate_slot(slot)
    if type(crop_seq) is not int:
        raise FarmError('PLOT_CHANGED', 'This plot has changed. Your farm has been refreshed.', 409)
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        row = _get_plot(s, owner, slot, now)
        if not row.crop:
            raise FarmError('PLOT_EMPTY', 'There is no crop on this plot.')
        if row.crop_seq != crop_seq:
            raise FarmError('PLOT_CHANGED', 'This plot has changed. Your farm has been refreshed.', 409)
        if plot_state(row, now) != 'growing':
            raise FarmError('ALREADY_RIPE', 'This crop is already ripe.')
        slug = row.crop
        ready_column = FarmPlot.next_fruit_at if slug == 'durian' else FarmPlot.ready_at
        # crop_seq is kept: the first-harvest guide and stale clients rely on it.
        changed = s.execute(update(FarmPlot).where(
            FarmPlot.owner == owner, FarmPlot.slot == slot, FarmPlot.crop_seq == crop_seq,
            FarmPlot.crop == slug, ready_column > now).values(**_clear_values(now)))
        if changed.rowcount != 1:
            raise FarmError('PLOT_CHANGED', 'This plot has changed. Your farm has been refreshed.', 409)
        return {**_me_snapshot(s, owner, level, day), 'uprooted': {'slot': slot, 'crop': slug}}


def _grow_time(slug, soil, fruits_taken=0):
    """From seed to ripe on this soil; for a later fruit of a tree, from one fruit to the next."""
    c = cfg.CROPS[slug]
    return (timedelta(hours=c['hours']) * cfg.SOILS[soil]['hours_pct'] / 100 if not fruits_taken
            else timedelta(hours=c['fruit_every_hours']))


def _sooner(row, delta, now):
    """The columns that make a growing crop ready `delta` sooner."""
    values = {'updated_at': now}
    if row.crop == 'durian':
        values['next_fruit_at'] = row.next_fruit_at - delta
        if row.fruits_taken == 0:
            values['ready_at'] = row.ready_at - delta
    else:
        values.update(ready_at=row.ready_at - delta, wither_at=row.wither_at - delta)
    return values


def use_fertilizer(owner, slot):
    _validate_slot(slot)
    day, level = today_key(), _level(owner)
    with _write_session() as s:
        _prepare(s, owner, level, day)
        now = _utcnow()
        row = _get_plot(s, owner, slot, now)
        if not row.crop:
            raise FarmError('PLOT_EMPTY', 'There is no crop on this plot.')
        ready = _ready(row)
        if ready <= now:
            raise FarmError('ALREADY_RIPE', 'This crop is already ripe.')
        if row.fertilizer_used:
            raise FarmError('ITEM_ALREADY_USED', 'Fertilizer was already used this cycle.')
        used = s.execute(update(FarmItem).where(
            FarmItem.owner == owner, FarmItem.item_type == 'fertilizer',
            FarmItem.quantity >= 1).values(quantity=FarmItem.quantity - 1))
        if used.rowcount != 1:
            raise FarmError('NO_ITEM', 'No fertilizer in inventory.')
        # At most half of the growing time, or a short crop would be ripe at once, again and again. The 60-second
        # first carrot is shorter still: never ripe before it was planted.
        delta = min(timedelta(minutes=cfg.FERTILIZER['minutes']), _grow_time(row.crop, row.soil, row.fruits_taken) / 2, ready - row.planted_at)
        ready_column = FarmPlot.next_fruit_at if row.crop == 'durian' else FarmPlot.ready_at
        changed = s.execute(update(FarmPlot).where(
            FarmPlot.owner == owner, FarmPlot.slot == slot, FarmPlot.crop_seq == row.crop_seq,
            FarmPlot.crop.isnot(None), ready_column == ready, ready_column > now,
            FarmPlot.fertilizer_used == 0).values(fertilizer_used=1, **_sooner(row, delta, now)))
        if changed.rowcount != 1:
            raise FarmError('ITEM_ALREADY_USED', 'This crop cycle has already changed.')
        return {**_me_snapshot(s, owner, level, day), 'new_ready_at': _iso(ready - delta)}


def _visible(viewer, owner):
    return isinstance(owner, str) and owner in moderation_db.visitable_friends(viewer)


def _require_visible(viewer, owner):
    if not _visible(viewer, owner):
        raise FarmError('FARM_NOT_VISIBLE', 'Farm not found.', 404)


def _log_visit(s, owner, actor, kind, amount, now, slot=None, crop=None):
    """What a friend did on the owner's farm, for the owner's log. Returns the row's id."""
    return s.execute(insert(FarmLog).values(owner=owner, actor=actor, kind=kind, slot=slot,
                                            crop=crop, amount=amount, created_at=now)).inserted_primary_key[0]


def _helpable(s, helper, owner, rows, now):
    """The growing plots this friend can still help: not yet theirs, and with a place left."""
    helpers = {}
    for slot, crop_seq, name in s.execute(select(FarmHelp.slot, FarmHelp.crop_seq, FarmHelp.helper).where(FarmHelp.owner == owner)):
        helpers.setdefault((slot, crop_seq), set()).add(name)
    return [row for row in rows if plot_state(row, now) == 'growing'
            and len(names := helpers.get((row.slot, row.crop_seq), ())) < cfg.HELP_MAX and helper not in names]


def help_grow(helper, owner):
    """Every growing plot of a friend's farm HELP_GROW_PCT of its full growing time sooner,
    never past ripe. Free; each crop takes it from HELP_MAX friends, once from each."""
    _require_visible(helper, owner)
    with _write_session() as s:
        now = _utcnow()
        rows = _helpable(s, helper, owner, _settle_owner(s, owner, now), now)
        if not rows:
            raise FarmError('NOTHING_TO_HELP', 'Nothing on this farm can be fertilized right now.')
        for row in rows:
            delta = min(_grow_time(row.crop, row.soil, row.fruits_taken) * cfg.HELP_GROW_PCT / 100, _ready(row) - now)
            s.execute(update(FarmPlot).where(FarmPlot.owner == owner, FarmPlot.slot == row.slot)
                      .values(**_sooner(row, delta, now)))
            s.execute(delete(FarmHelp).where(FarmHelp.owner == owner, FarmHelp.slot == row.slot, FarmHelp.crop_seq != row.crop_seq))
            s.execute(insert(FarmHelp).values(owner=owner, slot=row.slot, crop_seq=row.crop_seq, helper=helper, created_at=now))
        log_id = _log_visit(s, owner, helper, 'help', len(rows), now)
        purge_log(s, owner, now)
        return {'helped': [row.slot for row in rows], 'percent': cfg.HELP_GROW_PCT, '_log_id': log_id, '_at': now}


def _steals_today(s, thief, owner, day):
    return s.scalar(select(func.count()).select_from(FarmSteal).where(
        FarmSteal.thief == thief, FarmSteal.day == day, FarmSteal.owner == owner))


def _take_one(s, thief, owner, slot, now, day):
    """One theft from one plot, with every rule. The caller holds the write lock,
    has checked visibility, and undoes this plot's writes when it raises."""
    row = s.get(FarmPlot, (owner, slot))
    if row is None or not _settle(s, row, now).crop or plot_state(row, now) != 'ripe':
        raise FarmError('NOT_RIPE', 'There is no ripe crop on this plot.')
    ready = _ready(row)
    until = ready + timedelta(minutes=cfg.PROTECT_MINUTES)
    if now < until:
        raise FarmError('PROTECTED', 'The crop is protected.', 403, until=_iso(until))
    result = s.execute(insert(FarmSteal).values(
        thief=thief, owner=owner, slot=slot, crop_seq=row.crop_seq, crop=row.crop,
        amount=cfg.STEAL_AMOUNT, day=day, created_at=now).on_conflict_do_nothing(
            index_elements=['thief', 'owner', 'slot', 'crop_seq']))
    if result.rowcount != 1:
        raise FarmError('ALREADY_STOLEN', 'You already stole from this crop cycle.', 409)
    if _steals_today(s, thief, owner, day) > cfg.STEAL_DAILY_CAP:
        raise FarmError('DAILY_LIMIT', 'Daily limit for this friend reached.', 429, cap=cfg.STEAL_DAILY_CAP)
    slug = row.crop
    ready_column = FarmPlot.next_fruit_at if slug == 'durian' else FarmPlot.ready_at
    changed = s.execute(update(FarmPlot).where(
        FarmPlot.owner == owner, FarmPlot.slot == slot, FarmPlot.crop_seq == row.crop_seq,
        FarmPlot.crop == slug, ready_column <= now - timedelta(minutes=cfg.PROTECT_MINUTES),
        FarmPlot.yield_left >= cfg.STEAL_AMOUNT + math.ceil(row.yield_total * cfg.OWNER_KEEP_RATIO),
    ).values(yield_left=FarmPlot.yield_left - cfg.STEAL_AMOUNT, updated_at=now))
    if changed.rowcount != 1:
        raise FarmError('OWNER_PROTECTED', 'The owner keeps at least half the crop.', 409)
    _add_to_warehouse(s, thief, slug, cfg.STEAL_AMOUNT)
    return slug, _log_visit(s, owner, thief, 'steal', cfg.STEAL_AMOUNT, now, slot, slug)


def _require_theft_allowed(thief, owner):
    if thief == owner:
        raise FarmError('SELF_STEAL', 'You cannot steal from yourself.', 403)
    _require_visible(thief, owner)


def _theft_result(s, thief, owner, now, day, log_id):
    """The part both routes answer, plus the private keys the notification needs."""
    purge_log(s, owner, now)
    purge_steals(s, thief, now)
    return {'steals_today': _steals_today(s, thief, owner, day), 'warehouse_count': _warehouse_count(s, thief),
            '_log_id': log_id, '_at': now, '_day': day}


def steal(thief, owner, slot):
    _validate_slot(slot)
    _require_theft_allowed(thief, owner)
    day = today_key()
    with _write_session() as s:
        now = _utcnow()
        slug, log_id = _take_one(s, thief, owner, slot, now, day)
        return {'gained': cfg.STEAL_AMOUNT, 'crop': slug, 'yield_left_hidden': True,
                **_theft_result(s, thief, owner, now, day, log_id)}


def steal_all(thief, owner):
    """Every ripe plot of one friend's farm once, in slot order, in one transaction.

    Each plot goes through the rules of a single theft in its own savepoint: a
    refused plot leaves nothing behind and is reported by its code.
    """
    _require_theft_allowed(thief, owner)
    day = today_key()
    with _write_session() as s:
        now = _utcnow()
        slots = [row.slot for row in _settle_owner(s, owner, now) if plot_state(row, now) == 'ripe']
        stolen, skipped, refused, first_log = [], [], {}, None
        for slot in slots:
            try:
                with s.begin_nested():
                    slug, log_id = _take_one(s, thief, owner, slot, now, day)
            except FarmError as exc:
                refused[exc.code] = exc
                skipped.append({'slot': slot, 'code': exc.code})
            else:
                first_log = first_log or log_id
                stolen.append({'slot': slot, 'crop': slug, 'gained': cfg.STEAL_AMOUNT})
        if not stolen:
            # The two refusals about the thief, not the farm, keep their own code.
            raise (refused.get('DAILY_LIMIT') or refused.get('WAREHOUSE_FULL')
                   or FarmError('NOTHING_TO_STEAL', 'There is nothing to steal here right now.'))
        return {'stolen': stolen, 'skipped': skipped, 'gained': sum(plot['gained'] for plot in stolen),
                **_theft_result(s, thief, owner, now, day, first_log)}


def purge_log(s, owner, now):
    s.execute(delete(FarmLog).where(FarmLog.owner == owner,
        FarmLog.created_at < now - timedelta(days=cfg.LOG_RETENTION_DAYS)))


def purge_steals(s, thief, now):
    s.execute(delete(FarmSteal).where(FarmSteal.thief == thief,
        FarmSteal.created_at < now - timedelta(days=cfg.LOG_RETENTION_DAYS)))


def should_notify(owner, actor, kind, now, log_id):
    """One notice per friend and kind of visit in each window: only when no earlier row is in it."""
    with Session() as s:
        return s.scalar(select(FarmLog.id).where(
            FarmLog.owner == owner, FarmLog.actor == actor, FarmLog.kind == kind,
            FarmLog.created_at > now - timedelta(minutes=cfg.STOLEN_NOTIFY_WINDOW_MIN),
            FarmLog.id < log_id).limit(1)) is None


def _number(value, default):
    try:
        return max(0, min(2 ** 31, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


def list_log(owner, limit=50, since=0):
    """What happened on the farm, newest first: one event per person, Chicago day and kind,
    with its totals. `since` leaves out the rows up to that id; an event's id is its newest row's."""
    limit, since = min(100, _number(limit, 50)) or 1, _number(since, 0)
    with Session() as s:
        rows = s.execute(select(FarmLog.id, FarmLog.actor, FarmLog.kind, FarmLog.crop, FarmLog.amount, FarmLog.created_at).where(
            FarmLog.owner == owner, FarmLog.id > since, FarmLog.created_at >= _utcnow() - timedelta(days=cfg.LOG_RETENTION_DAYS))
            .order_by(FarmLog.created_at.desc(), FarmLog.id.desc())).all()
    events = {}
    for row in rows:
        day = row.created_at.replace(tzinfo=timezone.utc).astimezone(BUSINESS_TZ).date().isoformat()
        event = events.setdefault((day, row.actor, row.kind), {
            'id': row.id, 'day': day, 'actor': row.actor, 'kind': row.kind, 'amount': 0, 'crops': Counter(), 'created_at': _iso(row.created_at)})
        event['id'] = max(event['id'], row.id)
        event['amount'] += row.amount
        if row.crop:
            event['crops'][row.crop] += row.amount
    events = list(events.values())[:limit]
    identities = market_db.identities({e['actor'] for e in events})
    return {'today': today_key(), 'events': [
        {**e, 'crops': [{'crop': crop, 'n': n} for crop, n in e['crops'].most_common()],
         'actor_display': identities.get(e['actor'], {}).get('display_name', 'Member')} for e in events]}


def _open_to_theft(row, now, taken):
    """The plot has something for a friend; `taken` when they already had their share of this crop."""
    if plot_state(row, now) != 'ripe':
        return False
    # An unsettled tree: its current fruit is whole and a day old at least (WITHER_HOURS - fruit_every_hours), long past protection.
    if _missed_cycles(row, now):
        return True
    return (not taken and _ready(row) <= now - timedelta(minutes=cfg.PROTECT_MINUTES)
            and row.yield_left - cfg.STEAL_AMOUNT >= math.ceil(row.yield_total * cfg.OWNER_KEEP_RATIO))


def friend_farm(viewer, owner):
    _require_visible(viewer, owner)
    identity = market_db.identities([owner]).get(owner, {'username': owner, 'display_name': 'Member'})
    day = today_key()
    with _write_session() as s:
        now = _utcnow()
        rows = _settle_owner(s, owner, now)
        taken = set(s.execute(select(FarmSteal.slot, FarmSteal.crop_seq).where(
            FarmSteal.thief == viewer, FarmSteal.owner == owner)).all())
        count = _steals_today(s, viewer, owner, day)
        has_space = _warehouse_count(s, viewer) < cfg.WAREHOUSE_CAP
        helpable = {row.slot for row in _helpable(s, viewer, owner, rows, now)}
        plots = []
        for row in rows:
            plot = _plot_dict(row, now)
            stolen = (row.slot, row.crop_seq) in taken
            plot['stolen_by_me'] = stolen
            plot['helpable'] = row.slot in helpable
            plot['stealable'] = has_space and count < cfg.STEAL_DAILY_CAP and _open_to_theft(row, now, stolen)
            for key in ('yield_left', 'yield_total', 'fertilizer_used'):
                del plot[key]
            plots.append(plot)
        return {'owner': {key: identity[key] for key in ('username', 'display_name')},
                'plots': plots, 'steals_today': count, 'steal_cap': cfg.STEAL_DAILY_CAP}


def friends_overview(viewer):
    """`steal_count`: plots the viewer can still take from today. A full warehouse shows on the farm itself."""
    names = moderation_db.visitable_friends(viewer)
    identities, day = market_db.identities(names), today_key()
    with Session() as s:
        now = _utcnow()
        taken = set(s.execute(select(FarmSteal.owner, FarmSteal.slot, FarmSteal.crop_seq).where(
            FarmSteal.thief == viewer, FarmSteal.owner.in_(names))).all())
        # One indexed IN query, rather than a separate farm query per friend.
        counts = dict.fromkeys(names, 0)
        for row in s.scalars(select(FarmPlot).where(FarmPlot.owner.in_(names)).order_by(FarmPlot.owner, FarmPlot.slot)):
            if _open_to_theft(row, now, (row.owner, row.slot, row.crop_seq) in taken):
                counts[row.owner] += 1
        used = dict(s.execute(select(FarmSteal.owner, func.count()).where(
            FarmSteal.thief == viewer, FarmSteal.day == day, FarmSteal.owner.in_(names)).group_by(FarmSteal.owner)).all())
        friends = [{**identities.get(name, {'username': name, 'display_name': 'Member', 'avatar_url': None}),
                    'steal_count': min(count, max(0, cfg.STEAL_DAILY_CAP - used.get(name, 0)))} for name, count in counts.items()]
    return {'friends': sorted(friends, key=lambda r: (not r['steal_count'], r['display_name'], r['username']))}
