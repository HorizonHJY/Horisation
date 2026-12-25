"""Closed-beta coverage follows the registered routes so no endpoint is missed."""
import pytest

from tests.test_farm_plots import farm, client, social
from Backend.Controller import auth_controller, farm_controller


@pytest.mark.parametrize('role', ['user', 'vip', 'svip', 'admin', None, 'horizon'])
def test_default_closed_beta_on_every_route(client, social, monkeypatch, role):
    assert farm_controller.FARM_CLOSED_BETA is True
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda token: {'username': 'a', 'role': role} if token else None)
    rules = [r for r in client.application.url_map.iter_rules() if r.endpoint.startswith('farm.')]
    assert len(rules) == 17
    for rule in rules:
        method = next(iter(rule.methods - {'HEAD', 'OPTIONS'}))
        path = rule.rule.replace('<username>', 'b')
        response = client.open(path, method=method, json={} if method == 'POST' else None)
        if role == 'horizon':
            assert response.status_code in (200, 204, 400) or response.json['code'] == 'FARM_NOT_VISIBLE', (path, response.json)
        else:
            assert response.status_code == 403, path
            assert response.json == {'ok': False, 'error': 'Farm is in closed testing.'}
        client.as_user(None)
        assert client.open(path, method=method).status_code == 401, path
        client.as_user('a')


def test_flag_false_opens_every_route(client, social, monkeypatch):
    monkeypatch.setattr(farm_controller, 'FARM_CLOSED_BETA', False)
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda token: {'username': 'a', 'role': 'user'})
    for rule in client.application.url_map.iter_rules():
        if not rule.endpoint.startswith('farm.'):
            continue
        method = next(iter(rule.methods - {'HEAD', 'OPTIONS'}))
        response = client.open(rule.rule.replace('<username>', 'b'), method=method,
                               json={} if method == 'POST' else None)
        assert response.status_code in (200, 204, 400) or response.json['code'] == 'FARM_NOT_VISIBLE', (rule.rule, response.json)
