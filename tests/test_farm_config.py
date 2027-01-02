"""Approved economy values, rounding and income bands (no database)."""
import os
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import farm_config as cfg


@pytest.mark.parametrize(('value', 'expected'), [(2.4, 2), (5.6, 6), (2.5, 3), (0.5, 1)])
def test_round_half_up(value, expected):
    assert cfg._rhu(value) == expected


@pytest.mark.parametrize(('slug', 'hours', 'price', 'seed', 'unlock'), [
    ('carrot', 1, 2, 0, 0), ('wheat', 2, 3, 1, 50),
    ('soybean', 4, 7, 10, 150), ('corn', 8, 15, 26, 400),
    ('rapeseed', 12, 22, 28, 800), ('sunflower', 16, 30, 36, 1500),
    ('cotton', 24, 47, 62, 3000),
])
def test_coin_route_values(slug, hours, price, seed, unlock):
    c = cfg.crop(slug)
    assert (c['hours'], c['yield'], c['base_price'], c['seed'], c['unlock']) == (hours, 7 if slug == 'carrot' else 10, price, seed, unlock)
    assert c['unlock_level'] is None
    assert type(c['base_price']) is int


@pytest.mark.parametrize(('slug', 'level', 'hours', 'price', 'seed', 'matched'), [
    ('strawberry', 2, 3, 5, 5, 'soybean'),
    ('watermelon', 3, 6, 11, 17, 'corn'),
    ('grape', 4, 10, 19, 30, 'rapeseed'),
    ('mango', 5, 20, 38, 50, 'sunflower'),
])
def test_level_fruit_values_and_income(slug, level, hours, price, seed, matched):
    c, match = cfg.crop(slug), cfg.crop(matched)
    assert (c['unlock_level'], c['hours'], c['base_price'], c['seed']) == (level, hours, price, seed)
    assert c['unlock'] is None and c['yield'] == 10
    assert per_hour(slug) == per_hour(matched)


def per_hour(slug, soil=0, price=None, fertilized=False):
    """Coins a plot earns in an hour when it is never left empty."""
    c, land = cfg.crop(slug), cfg.SOILS[soil]
    hours = c['hours'] * land['hours_pct'] / 100
    coins = (c['yield'] + land['bonus']) * (price or c['base_price']) - c['seed']
    if fertilized:
        return (coins - cfg.FERTILIZER['price']) / (hours - min(cfg.FERTILIZER['minutes'] / 60, hours / 2))
    return coins / hours


@pytest.mark.parametrize('route', [
    ['carrot', 'wheat', 'soybean', 'corn', 'rapeseed', 'sunflower', 'cotton'],  # bought with coins
    ['carrot', 'strawberry', 'watermelon', 'grape', 'mango'],                   # opened by level
])
def test_a_crop_that_is_harder_to_unlock_never_earns_less(route):
    assert sorted(route, key=lambda slug: (cfg.crop(slug)['unlock'] or 0, cfg.crop(slug)['unlock_level'] or 0)) == route
    income = [per_hour(slug) for slug in route]
    assert income == sorted(income) and 14 <= income[0] and income[-1] <= 17


def test_fertilizer_on_a_hot_day_is_a_bonus_and_no_loop():
    """On every soil, at the day's best price: a fertilized crop still takes half its time, and
    fertilizing every single one earns at most two fifths more."""
    for slug in set(cfg.CROPS) - {'durian'}:
        hot = cfg._rhu(cfg.crop(slug)['base_price'] * cfg.HOT_SALE_MULT)
        for soil in range(len(cfg.SOILS) if slug not in cfg.TREE_CROPS else 1):
            assert per_hour(slug, soil, hot, fertilized=True) <= per_hour(slug, soil, hot) * 1.4, (slug, soil)


def test_durian_values_and_income():
    c = cfg.crop('durian')
    assert (c['unlock_level'], c['hours'], c['fruit_every_hours'], c['fruit_cycles']) == (6, 48, 24, 7)
    assert (c['seed'], c['yield'], c['base_price'], c['unlock']) == (500, 10, 60, None)
    income = (7 * 10 * c['base_price'] - c['seed']) / (c['hours'] + 7 * c['fruit_every_hours'])
    assert income > per_hour('cotton')


def test_constants_and_lookup():
    cfg.validate_config()
    assert cfg.PLOT_PRICES == {6: 100, 7: 200, 8: 400, 9: 800, 10: 1500, 11: 3000}
    assert (cfg.START_PLOTS, cfg.MAX_PLOTS, cfg.WAREHOUSE_CAP) == (6, 12, 200)
    assert cfg.FERTILIZER == {'price': 20, 'minutes': 60}
    assert (cfg.STEAL_AMOUNT, cfg.STEAL_DAILY_CAP, cfg.HELP_GROW_PCT, cfg.HELP_MAX) == (1, 10, 6, 3)
    assert cfg.TREE_PITS == {12: dict(level=5, crops=('mango',)), 13: dict(level=6, crops=('durian',))}
    assert cfg.TREE_CROPS == {'mango', 'durian'} and not hasattr(cfg, 'SAME_CROP_LIMIT')
    assert (cfg.WITHER_HOURS, cfg.PROTECT_MINUTES, cfg.OWNER_KEEP_RATIO) == (48, 30, 0.5)
    assert cfg.PRICE_JITTER == (0.90, 1.10) and cfg.HOT_SALE_MULT == 1.50
    assert cfg.LOG_RETENTION_DAYS == 30 and cfg.WRITE_RATE == (20, 60)
    assert cfg.crop('unknown') is None and cfg.crop([]) is None


def test_the_page_says_the_same_hot_sale_rise():
    rise = f'+{round((cfg.HOT_SALE_MULT - 1) * 100)}%'
    for lang in ('zh', 'en'):
        text = (Path(__file__).parents[1] / f'frontend/src/i18n/{lang}.js').read_text(encoding='utf-8')
        assert re.findall(r'"hot": "[^"]*(\+\d+%)"', text) == [rise]
