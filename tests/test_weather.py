import json
from io import BytesIO

import pytest
from flask import Flask
from Backend.Controller import weather_controller as weather


@pytest.fixture
def client(monkeypatch):
    app = Flask(__name__)
    app.register_blueprint(weather.weather_bp)
    monkeypatch.setattr(weather, '_cache', {'data': None, 'ts': 0})
    return app.test_client()


@pytest.mark.parametrize('wind', [True, False])
def test_weather(client, monkeypatch, wind):
    current = dict(temperature_2m=13.3, apparent_temperature=11, weather_code=3)
    if wind:
        current.update(wind_speed_10m=18.42, wind_gusts_10m=31)
    daily = dict(weather_code=[3, 61], temperature_2m_max=[13, 17], temperature_2m_min=[1, -2])
    urls = []

    def fake(url, timeout):
        urls.append(url)
        return BytesIO(json.dumps(dict(current=current, daily=daily)).encode())

    monkeypatch.setattr(weather, 'urlopen', fake)
    response = client.get('/api/weather')
    assert response.status_code == 200
    assert all(k in urls[0] for k in ('wind_speed_10m', 'wind_gusts_10m', 'wind_speed_unit=kmh'))
    d = response.json
    assert d['wmo'] == 3 and d['tomorrow']['wmo'] == 61
    assert d['wind_speed_kmh'] == (18.4 if wind else None)
    assert d['wind_gusts_kmh'] == (31.0 if wind else None)
    assert d['temp'] == d['temp_f'] == 56 and d['temp_c'] == 13
    assert d['feels_like'] == d['feels_like_f'] == 52 and d['feels_like_c'] == 11
    assert d['greeting'] and d['label'] == 'Overcast' and d['icon'] == 'fa-cloud'
    assert d['tomorrow']['high_f'] == 63 and d['tomorrow']['low_f'] == 28


def test_outage(client, monkeypatch):
    def fail(url, timeout):
        raise OSError('offline')

    monkeypatch.setattr(weather, 'urlopen', fail)
    response = client.get('/api/weather')
    assert response.status_code == 502 and not response.json['ok']
    weather._cache['data'] = {'temp': 56}
    assert client.get('/api/weather').json == dict(ok=True, stale=True, temp=56)
