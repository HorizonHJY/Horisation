"""POST /api/farm/uproot: only a growing crop, nothing refunded, no ledger row."""
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from tests.test_farm_economy import farm, client, fund, set_xp
from tests.test_farm_concurrency import race
from Backend.Controller import auth_controller, farm_db as db


def ledger_rows():
    with db.Session() as s:
        return [(r.kind, r.delta, r.ref) for r in s.scalars(select(db.FarmCoinLedger).order_by(db.FarmCoinLedger.id))]


def test_uproot_growing_clears_plot_without_refund_ledger_or_xp(client, farm):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    planted = client.post('/api/farm/plant', json={'slot': 0, 'crop': 'wheat'}).json
    before, coins = ledger_rows(), planted['coins']
    response = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 1, 'owner': 'b'})
    assert response.status_code == 200
    body = response.json
    assert body['ok'] and body['uprooted'] == {'slot': 0, 'crop': 'wheat'}
    plot = body['plots'][0]
    assert (plot['crop'], plot['state'], plot['crop_seq']) == (None, 'empty', 1)
    assert (plot['planted_at'], plot['ready_at'], plot['wither_at'], plot['yield_left']) == (None, None, None, 0)
    assert body['coins'] == coins and body['warehouse_count'] == 0
    assert set(body) >= {'plots', 'coins', 'level', 'unlocked', 'free_seeds', 'items', 'today'}
    assert ledger_rows() == before
    assert 'farm_xp_awarded' not in body
    from Backend.Controller import xp_db
    assert xp_db.get_xp('a') == 0
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmLog)) == 0


def test_uproot_then_replant_same_slot(client, farm):
    client.post('/api/farm/plant', json={'slot': 2, 'crop': 'carrot'})
    assert client.post('/api/farm/uproot', json={'slot': 2, 'crop_seq': 1}).status_code == 200
    again = client.post('/api/farm/plant', json={'slot': 2, 'crop': 'carrot'}).json
    assert again['ok'] and again['planted']['crop_seq'] == 2 and again['planted']['state'] == 'growing'
    # The stale sequence can no longer remove the new crop.
    stale = client.post('/api/farm/uproot', json={'slot': 2, 'crop_seq': 1})
    assert stale.status_code == 409 and stale.json['code'] == 'PLOT_CHANGED'
    assert db.get_me('a')['plots'][2]['crop'] == 'carrot'


def test_uproot_rejects_empty_ripe_and_withered(client, farm):
    clock = farm[1]
    empty = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 0})
    assert empty.status_code == 400 and empty.json['code'] == 'PLOT_EMPTY'
    client.post('/api/farm/plant', json={'slot': 0, 'crop': 'carrot'})
    clock['now'] += timedelta(seconds=60)  # the first carrot is ready after a minute
    ripe = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 1})
    assert ripe.status_code == 400 and ripe.json['code'] == 'ALREADY_RIPE'
    assert db.get_me('a')['plots'][0]['yield_left'] == 10
    clock['now'] += timedelta(hours=49)
    gone = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 1})
    assert gone.status_code == 400 and gone.json['code'] == 'PLOT_EMPTY'


@pytest.mark.parametrize('seq', [None, 0, 2, -1, '1', 1.0, True, [], {}])
def test_uproot_rejects_wrong_crop_seq(client, farm, seq):
    client.post('/api/farm/plant', json={'slot': 0, 'crop': 'carrot'})
    response = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': seq})
    assert response.status_code == 409 and response.json['code'] == 'PLOT_CHANGED'
    assert db.get_me('a')['plots'][0]['crop'] == 'carrot'


@pytest.mark.parametrize('slot', [None, -1, 14, True, 1.5, '0', [], {}])
def test_uproot_slot_validation_and_locked_plot(client, farm, slot):
    response = client.post('/api/farm/uproot', json={'slot': slot, 'crop_seq': 1})
    assert response.status_code == 400 and response.json['code'] == 'BAD_SLOT'
    assert client.post('/api/farm/uproot', json={'slot': 6, 'crop_seq': 0}).status_code == 404


def test_uproot_double_click_succeeds_once(farm):
    db.plant('a', 0, 'carrot')
    results = race([lambda: db.uproot('a', 0, 1)] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['OK', 'PLOT_EMPTY']
    assert db.get_me('a')['plots'][0]['crop_seq'] == 1


def test_uproot_racing_replant_never_removes_the_new_crop(farm):
    db.plant('a', 0, 'carrot')
    db.uproot('a', 0, 1)
    db.plant('a', 0, 'carrot')
    with pytest.raises(db.FarmError) as err:
        db.uproot('a', 0, 1)
    assert err.value.code == 'PLOT_CHANGED' and err.value.status == 409


def test_uproot_durian_keeps_sapling_spent_and_frees_limit(farm):
    set_xp('a', 30000)
    db.get_me('a')
    db.plant('a', 13, 'durian')
    before = ledger_rows()
    assert db.get_me('a')['free_seeds'] == {'durian': 0}
    result = db.uproot('a', 13, 1)
    assert result['plots'][-1]['crop'] is None and 'durian' not in result['plots'][-1]
    assert result['free_seeds'] == {'durian': 0} and ledger_rows() == before
    with pytest.raises(db.InsufficientCoins):
        db.plant('a', 13, 'durian')  # the sapling now costs coins; the pit is free again


def test_uproot_durian_between_fruit_cycles(farm):
    clock = farm[1]
    set_xp('a', 30000)
    db.get_me('a')
    db.plant('a', 13, 'durian')
    clock['now'] += timedelta(hours=48, minutes=1)
    with pytest.raises(db.FarmError) as err:
        db.uproot('a', 13, 1)
    assert err.value.code == 'ALREADY_RIPE'
    db.harvest('a', 13)
    seq = db.get_me('a')['plots'][-1]['crop_seq']
    assert seq == 2 and db.get_me('a')['plots'][-1]['state'] == 'growing'
    assert db.uproot('a', 13, seq)['plots'][-1]['crop'] is None


def test_uproot_owner_isolation_and_auth(client, farm):
    client.post('/api/farm/plant', json={'slot': 0, 'crop': 'carrot'})
    client.as_user('b')
    other = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 1})
    assert other.json['code'] in ('PLOT_EMPTY', 'PLOT_CHANGED')
    assert db.get_me('a')['plots'][0]['crop'] == 'carrot'
    client.as_user(None)
    assert client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 1}).status_code == 401


@pytest.mark.parametrize('role', ['user', 'vip', 'svip', 'admin'])
def test_uproot_closed_beta_403(client, farm, monkeypatch, role):
    client.post('/api/farm/plant', json={'slot': 0, 'crop': 'carrot'})
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda token: {'username': 'a', 'role': role} if token else None)
    response = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 1})
    assert response.status_code == 403
    assert db.get_me('a')['plots'][0]['crop'] == 'carrot'


def test_uproot_shares_the_write_limiter(client, farm):
    cap = db.cfg.WRITE_RATE[0]
    for _ in range(cap):
        client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 0})
    limited = client.post('/api/farm/uproot', json={'slot': 0, 'crop_seq': 0})
    assert limited.status_code == 429 and limited.json['code'] == 'RATE_LIMITED'
