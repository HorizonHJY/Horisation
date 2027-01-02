"""Farm economy knobs. Integer coin prices use round-half-up, never round()."""


def _rhu(value):
    return int(value + 0.5)


# slug -> bilingual names, category, growth hours, yield, unit price, seed cost,
# one-time coin unlock (None for level-only crops), platform unlock level. Coins per
# hour, (yield * price - seed) / hours, rise a little with every unlock: 14 for the
# carrot to 17 for cotton (tests/test_farm_config.py keeps the order).
CROPS = {
    'carrot': dict(zh='胡萝卜', en='Carrot', category='veg', hours=1, yield_=7, base_price=2, seed=0, unlock=0, unlock_level=None),
    'wheat': dict(zh='小麦', en='Wheat', category='grain', hours=2, yield_=10, base_price=3, seed=1, unlock=50, unlock_level=None),
    'soybean': dict(zh='大豆', en='Soybean', category='oil', hours=4, yield_=10, base_price=7, seed=10, unlock=150, unlock_level=None),
    'corn': dict(zh='玉米', en='Corn', category='grain', hours=8, yield_=10, base_price=15, seed=26, unlock=400, unlock_level=None),
    'rapeseed': dict(zh='油菜', en='Rapeseed', category='oil', hours=12, yield_=10, base_price=22, seed=28, unlock=800, unlock_level=None),
    'sunflower': dict(zh='向日葵', en='Sunflower', category='cash', hours=16, yield_=10, base_price=30, seed=36, unlock=1500, unlock_level=None),
    'cotton': dict(zh='棉花', en='Cotton', category='cash', hours=24, yield_=10, base_price=47, seed=62, unlock=3000, unlock_level=None),
    'strawberry': dict(zh='草莓', en='Strawberry', category='fruit', hours=3, yield_=10, base_price=5, seed=5, unlock=None, unlock_level=2),
    'watermelon': dict(zh='西瓜', en='Watermelon', category='fruit', hours=6, yield_=10, base_price=11, seed=17, unlock=None, unlock_level=3),
    'grape': dict(zh='葡萄', en='Grape', category='fruit', hours=10, yield_=10, base_price=19, seed=30, unlock=None, unlock_level=4),
    'mango': dict(zh='芒果', en='Mango', category='fruit', hours=20, yield_=10, base_price=38, seed=50, unlock=None, unlock_level=5),
    'durian': dict(zh='榴莲树', en='Durian Tree', category='fruit', hours=48, yield_=10, base_price=60, seed=500, unlock=None, unlock_level=6, fruit_every_hours=24, fruit_cycles=7),
}
for _slug, _config in CROPS.items():
    _config['slug'] = _slug
    _config['yield'] = _config.pop('yield_')

MAX_PLOTS = 12
START_PLOTS = 6
PLOT_PRICES = {6: 100, 7: 200, 8: 400, 9: 800, 10: 1500, 11: 3000}
# Trees do not grow in the field. Each stands in a pit of its own beside it: a
# pit is a plot row with a slot number past the field's, opens for free at a
# platform level and takes only the crops listed. Field crops have no planting
# limit (the 3-per-crop cap was removed 2026-12-24); a tree's limit is its pit.
TREE_PITS = {12: dict(level=5, crops=('mango',)), 13: dict(level=6, crops=('durian',))}
TREE_CROPS = frozenset(slug for pit in TREE_PITS.values() for slug in pit['crops'])
# A field plot's soil, by level: the coins that raise it here from the level
# below, produce added to every crop, percent of the crop's growth time.
SOILS = (
    dict(price=0, bonus=0, hours_pct=100),
    dict(price=2500, bonus=1, hours_pct=100),
    dict(price=8000, bonus=2, hours_pct=90),
    dict(price=25000, bonus=3, hours_pct=80),
)
WITHER_HOURS = 48
PROTECT_MINUTES = 30
WAREHOUSE_CAP = 200
STEAL_AMOUNT = 1
STEAL_DAILY_CAP = 10  # from each friend; there is no total over all of them
OWNER_KEEP_RATIO = 0.5
FERTILIZER = {'price': 20, 'minutes': 60}  # or half of the growing time, whichever is shorter
# A friend's help: percent of the full growing time each, and how many friends can help one crop. Free, once per friend and crop.
HELP_GROW_PCT = 6
HELP_MAX = 3
PRICE_JITTER = (0.90, 1.10)
HOT_SALE_MULT = 1.50
PRICE_HISTORY_DAYS = (7, 30)
LOG_RETENTION_DAYS = 30
STOLEN_NOTIFY_WINDOW_MIN = 60
SHOP_CATEGORIES = ['veg', 'grain', 'oil', 'cash', 'fruit', 'items']
WRITE_RATE = (20, 60)


def crop(slug):
    """Unknown slugs return None; callers choose their endpoint's error code."""
    return CROPS.get(slug) if isinstance(slug, str) else None


def validate_config():
    assert 0 < START_PLOTS <= MAX_PLOTS
    assert set(PLOT_PRICES) == set(range(START_PLOTS, MAX_PLOTS))
    assert all(type(price) is int and price > 0 for price in PLOT_PRICES.values())
    assert len({c['slug'] for c in CROPS.values()}) == len(CROPS)
    for slug, c in CROPS.items():
        assert c['slug'] == slug and len(slug) <= 16
        assert c['category'] in SHOP_CATEGORIES and c['category'] != 'items'
        assert c['hours'] > 0 and type(c['yield']) is int and c['yield'] > 0
        assert type(c['base_price']) is int and c['base_price'] >= 1
        assert type(c['seed']) is int and c['seed'] >= 0
        if c['unlock_level'] is not None:
            assert c['unlock'] is None and c['unlock_level'] >= 2
        else:
            assert type(c['unlock']) is int and c['unlock'] >= 0
    assert all(slot >= MAX_PLOTS and pit['level'] >= 2 and pit['crops'] and set(pit['crops']) <= set(CROPS)
               for slot, pit in TREE_PITS.items())
    assert sum(len(pit['crops']) for pit in TREE_PITS.values()) == len(TREE_CROPS)
    assert all((CROPS[slug]['unlock_level'] or 0) <= pit['level'] for pit in TREE_PITS.values() for slug in pit['crops'])
    assert SOILS[0] == dict(price=0, bonus=0, hours_pct=100)
    for below, soil in zip(SOILS, SOILS[1:]):
        assert all(type(value) is int for value in soil.values())
        assert soil['price'] > below['price'] and soil['bonus'] >= below['bonus']
        assert 0 < soil['hours_pct'] <= below['hours_pct']
    assert HELP_GROW_PCT > 0 and HELP_MAX > 0 and HELP_GROW_PCT * HELP_MAX < 100
    assert 0 < PRICE_JITTER[0] <= PRICE_JITTER[1] and HOT_SALE_MULT >= 1
    assert WAREHOUSE_CAP >= max(c['yield'] for c in CROPS.values()) + SOILS[-1]['bonus']


validate_config()
