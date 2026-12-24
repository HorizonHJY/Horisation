"""GET /shop carries what the page needs to explain unlocking and earning XP."""
import pytest

from tests.test_farm_economy import farm, client, set_xp
from Backend.Controller import farm_config as cfg, xp_db


@pytest.mark.parametrize(('xp', 'level', 'next_xp'), [(0, 1, 100), (99, 1, 100), (100, 2, 450), (460, 3, 1500), (30000, 6, None)])
def test_progress_is_the_platform_level(client, xp, level, next_xp):
    set_xp('a', xp)
    shop = client.get('/api/farm/shop').json
    assert shop['progress'] == xp_db.level_for(xp)
    assert (shop['progress']['level'], shop['progress']['xp'], shop['progress']['next_xp']) == (level, xp, next_xp)
    assert client.get('/api/farm/me').json['level'] == level


def test_levels_match_the_table_and_cover_every_level_crop(client):
    levels = client.get('/api/farm/shop').json['levels']
    assert [(r['level'], r['name'], r['name_en'], r['xp']) for r in levels] == xp_db.LEVELS
    known = {r['level'] for r in levels}
    assert all(c['unlock_level'] in known for c in cfg.CROPS.values() if c['unlock_level'])


def test_xp_sources_are_the_rules_award_applies(client):
    sources = {r['kind']: r for r in client.get('/api/farm/shop').json['xp_sources']}
    received = sources.pop('review_recv')
    assert {kind: (r['xp'], r['per_day']) for kind, r in sources.items()} == xp_db.RULES
    assert received == {'kind': 'review_recv', 'xp': 10, 'per_day': None, 'by_rating': {'5': 10, '4': 5, '3': 2}}
