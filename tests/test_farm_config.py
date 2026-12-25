"""Approved economy values, rounding and income bands (no database)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import farm_config as cfg


@pytest.mark.parametrize(('value', 'expected'), [(2.4, 2), (5.6, 6), (2.5, 3), (0.5, 1)])
def test_round_half_up(value, expected):
    assert cfg._rhu(value) == expected


@pytest.mark.parametrize(('slug', 'hours', 'price', 'seed', 'unlock'), [
    ('carrot', 1, 1, 0, 0), ('wheat', 2, 2, 2, 50),
    ('soybean', 4, 6, 10, 150), ('corn', 8, 12, 20, 400),
    ('rapeseed', 12, 19, 30, 800), ('sunflower', 16, 26, 40, 1500),
    ('cotton', 24, 40, 60, 3000),
])
def test_coin_route_values(slug, hours, price, seed, unlock):
    c = cfg.crop(slug)
    assert (c['hours'], c['yield'], c['base_price'], c['seed'], c['unlock']) == (hours, 10, price, seed, unlock)
    assert c['unlock_level'] is None
    assert type(c['base_price']) is int
    # The approved literal table is NOT strictly monotonic: wheat < carrot,
    # cotton < sunflower. Preserve those decisions rather than retune them.
    assert 9 <= (10 * price - seed) / hours <= 15


@pytest.mark.parametrize(('slug', 'level', 'hours', 'price', 'seed', 'matched'), [
    ('strawberry', 2, 3, 4, 4, 'soybean'),
    ('watermelon', 3, 6, 9, 15, 'corn'),
    ('grape', 4, 10, 16, 25, 'rapeseed'),
    ('mango', 5, 20, 33, 50, 'cotton'),
])
def test_level_fruit_values_and_income(slug, level, hours, price, seed, matched):
    c, match = cfg.crop(slug), cfg.crop(matched)
    assert (c['unlock_level'], c['hours'], c['base_price'], c['seed']) == (level, hours, price, seed)
    assert c['unlock'] is None and c['yield'] == 10
    income = (10 * price - seed) / hours
    target = (10 * match['base_price'] - match['seed']) / match['hours']
    assert abs(income / target - 1) <= 0.15


def test_durian_values_and_income():
    c, cotton = cfg.crop('durian'), cfg.crop('cotton')
    assert (c['unlock_level'], c['hours'], c['fruit_every_hours'], c['fruit_cycles']) == (6, 48, 24, 7)
    assert (c['seed'], c['yield'], c['base_price'], c['unlock']) == (500, 10, 60, None)
    income = (7 * 10 * c['base_price'] - c['seed']) / (c['hours'] + 7 * c['fruit_every_hours'])
    assert income > (10 * cotton['base_price'] - cotton['seed']) / cotton['hours']


def test_constants_and_lookup():
    cfg.validate_config()
    assert cfg.PLOT_PRICES == {6: 100, 7: 200, 8: 400, 9: 800, 10: 1500, 11: 3000}
    assert (cfg.START_PLOTS, cfg.MAX_PLOTS, cfg.WAREHOUSE_CAP) == (6, 12, 200)
    assert cfg.FERTILIZER == {'price': 20, 'minutes': 60}
    assert (cfg.STEAL_AMOUNT, cfg.STEAL_DAILY_CAP) == (1, 10)
    assert cfg.TREE_PITS == {12: dict(level=5, crops=('mango',)), 13: dict(level=6, crops=('durian',))}
    assert cfg.TREE_CROPS == {'mango', 'durian'} and not hasattr(cfg, 'SAME_CROP_LIMIT')
    assert (cfg.WITHER_HOURS, cfg.PROTECT_MINUTES, cfg.OWNER_KEEP_RATIO) == (48, 30, 0.5)
    assert cfg.PRICE_JITTER == (0.90, 1.10) and cfg.HOT_SALE_MULT == 1.20
    assert cfg.LOG_RETENTION_DAYS == 30 and cfg.WRITE_RATE == (20, 60)
    assert cfg.crop('unknown') is None and cfg.crop([]) is None
