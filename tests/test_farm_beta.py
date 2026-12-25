"""Who may use the farm. The checks follow the registered routes so no endpoint is missed."""
import pytest

from tests.test_farm_plots import farm, client, social
from Backend.Controller import auth_controller, farm_controller


def _as_role(monkeypatch, role):
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda token: {'username': 'a', 'role': role} if token else None)


def _calls(client):
    rules = [r for r in client.application.url_map.iter_rules() if r.endpoint.startswith('farm.')]
    assert len(rules) == 17
    for rule in rules:
        method = next(iter(rule.methods - {'HEAD', 'OPTIONS'}))
        yield rule.rule.replace('<username>', 'b'), method, {} if method == 'POST' else None


@pytest.mark.parametrize('role', ['user', 'vip', 'svip', 'admin', 'horizon'])
def test_every_member_may_use_every_route_and_a_guest_none(client, social, monkeypatch, role):
    assert farm_controller.FARM_CLOSED_BETA is False
    _as_role(monkeypatch, role)
    for path, method, body in _calls(client):
        response = client.open(path, method=method, json=body)
        assert response.status_code in (200, 204, 400) or response.json['code'] == 'FARM_NOT_VISIBLE', (path, response.json)
        client.as_user(None)
        assert client.open(path, method=method).status_code == 401, path
        client.as_user('a')


@pytest.mark.parametrize('role', ['user', 'admin', None])
def test_the_switch_still_closes_every_route(client, social, monkeypatch, role):
    monkeypatch.setattr(farm_controller, 'FARM_CLOSED_BETA', True)
    _as_role(monkeypatch, role)
    for path, method, body in _calls(client):
        response = client.open(path, method=method, json=body)
        assert response.status_code == 403, path
        assert response.json == {'ok': False, 'error': 'Farm is in closed testing.'}


@pytest.mark.parametrize('role', ['user', 'horizon'])
def test_xp_guide_is_the_same_for_everyone(client, monkeypatch, role):
    _as_role(monkeypatch, role)
    kinds = {r['kind'] for r in client.get('/api/farm/shop').json['xp_sources']}
    assert {'pet_care', 'pet_touch', 'daily_sign', 'farm_daily'} <= kinds
