"""
Weather API endpoint for Horisation.
Pulls current weather from Open-Meteo (free, no API key needed).
Caches results in memory for 10 minutes to avoid redundant API calls.
"""

from flask import Blueprint, jsonify
from urllib.request import urlopen
import json
import time

weather_bp = Blueprint('weather', __name__)

# St. Louis coordinates
LAT = 38.6270
LON = -90.1994

_cache = {'data': None, 'ts': 0}
CACHE_TTL = 600  # 10 minutes

_hist_cache = {'data': None, 'ts': 0}
HIST_CACHE_TTL = 3600  # 1 hour — daily data doesn't change hour to hour

PAST_DAYS = 23       # today + 7 forecast + 23 past = 31 points (rolling month)
FORECAST_DAYS = 7

WMO_CODES = {
    0:  {'icon': 'fa-sun',           'label': 'Clear'},
    1:  {'icon': 'fa-sun',           'label': 'Mostly clear'},
    2:  {'icon': 'fa-cloud-sun',     'label': 'Partly cloudy'},
    3:  {'icon': 'fa-cloud',         'label': 'Overcast'},
    45: {'icon': 'fa-smog',          'label': 'Foggy'},
    48: {'icon': 'fa-smog',          'label': 'Depositing rime fog'},
    51: {'icon': 'fa-cloud-rain',    'label': 'Light drizzle'},
    53: {'icon': 'fa-cloud-rain',    'label': 'Moderate drizzle'},
    55: {'icon': 'fa-cloud-rain',    'label': 'Dense drizzle'},
    56: {'icon': 'fa-cloud-rain',    'label': 'Light freezing drizzle'},
    57: {'icon': 'fa-cloud-rain',    'label': 'Dense freezing drizzle'},
    61: {'icon': 'fa-cloud-showers-heavy', 'label': 'Slight rain'},
    63: {'icon': 'fa-cloud-showers-heavy', 'label': 'Moderate rain'},
    65: {'icon': 'fa-cloud-showers-heavy', 'label': 'Heavy rain'},
    66: {'icon': 'fa-cloud-showers-heavy', 'label': 'Light freezing rain'},
    67: {'icon': 'fa-cloud-showers-heavy', 'label': 'Heavy freezing rain'},
    71: {'icon': 'fa-snowflake',     'label': 'Slight snow'},
    73: {'icon': 'fa-snowflake',     'label': 'Moderate snow'},
    75: {'icon': 'fa-snowflake',     'label': 'Heavy snow'},
    77: {'icon': 'fa-snowflake',     'label': 'Snow grains'},
    80: {'icon': 'fa-cloud-rain',    'label': 'Slight rain showers'},
    81: {'icon': 'fa-cloud-rain',    'label': 'Moderate rain showers'},
    82: {'icon': 'fa-cloud-rain',    'label': 'Violent rain showers'},
    85: {'icon': 'fa-snowflake',     'label': 'Slight snow showers'},
    86: {'icon': 'fa-snowflake',     'label': 'Heavy snow showers'},
    95: {'icon': 'fa-bolt',          'label': 'Thunderstorm'},
    96: {'icon': 'fa-bolt',          'label': 'Thunderstorm with slight hail'},
    99: {'icon': 'fa-bolt',          'label': 'Thunderstorm with heavy hail'},
}


def _time_of_day():
    """Return 'morning', 'afternoon', or 'evening' in the operator's timezone.

    EC2 defaults to UTC, so `time.localtime()` here said 'Good evening' at 3pm
    Central. The whole product is targeted at St. Louis, so Central is the
    only right reference clock — keep it hard-coded here rather than reading
    the server timezone the reader cannot see.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    h = datetime.now(ZoneInfo('America/Chicago')).hour
    if h < 12:
        return 'morning'
    elif h < 18:
        return 'afternoon'
    else:
        return 'evening'


def _greeting(name):
    t = _time_of_day()
    return {
        'morning':   f'Good morning, {name}',
        'afternoon': f'Good afternoon, {name}',
        'evening':   f'Good evening, {name}',
    }[t]


@weather_bp.route('/api/weather')
def get_weather():
    now = time.time()

    # Return cached data if still fresh
    if _cache['data'] and now - _cache['ts'] < CACHE_TTL:
        return jsonify({'ok': True, ** _cache['data']})

    # Fetch from Open-Meteo
    url = (
        f'https://api.open-meteo.com/v1/forecast?'
        f'latitude={LAT}&longitude={LON}'
        f'&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m,wind_gusts_10m'
        '&wind_speed_unit=kmh'
        f'&daily=sunrise,sunset,temperature_2m_max,temperature_2m_min,weather_code'
        f'&timezone=America/Chicago'
    )
    try:
        resp = urlopen(url, timeout=5)
        data = json.loads(resp.read().decode())
    except Exception as e:
        # If fetch fails, return stale cache if we have it
        if _cache['data']:
            return jsonify({'ok': True, ** _cache['data'], 'stale': True})
        return jsonify({'ok': False, 'error': str(e)}), 502

    current = data.get('current', {})
    daily   = data.get('daily', {})

    temp       = current.get('temperature_2m')
    feels_like = current.get('apparent_temperature')
    wmo_code   = current.get('weather_code', 0)
    sunrise    = (daily.get('sunrise') or [''])[0] if daily.get('sunrise') else ''
    sunset     = (daily.get('sunset') or [''])[0] if daily.get('sunset') else ''

    # Tomorrow is index 1 of each daily array. Open-Meteo returns 7 days by
    # default; if we somehow only got today, hide tomorrow fields.
    def _idx(arr, i):
        if not isinstance(arr, list) or len(arr) <= i:
            return None
        return arr[i]
    tmr_max_c  = _idx(daily.get('temperature_2m_max'), 1)
    tmr_min_c  = _idx(daily.get('temperature_2m_min'), 1)
    tmr_code   = _idx(daily.get('weather_code'), 1)
    tmr_date   = _idx(daily.get('time'), 1) if isinstance(daily.get('time'), list) else None

    weather_info = WMO_CODES.get(wmo_code, {'icon': 'fa-question', 'label': 'Unknown'})
    tmr_info     = WMO_CODES.get(tmr_code or -1, {'icon': 'fa-question', 'label': ''})

    # Open-Meteo answers in Celsius unless told otherwise; the site showed those
    # numbers with an F sign until 2026-09-20. Both units go out now, and the
    # unit is in the key so that mistake cannot come back quietly.
    def c_to_f(c):
        return round(c * 9 / 5 + 32)

    def wind(key):
        value = current.get(key)
        return None if value is None else round(float(value), 1)

    result = {
        'wmo': current.get('weather_code'),
        'wind_speed_kmh': wind('wind_speed_10m'),
        'wind_gusts_kmh': wind('wind_gusts_10m'),
        'city':       'St. Louis',
        'temp':       c_to_f(temp) if temp is not None else None,          # °F, for older clients
        'feels_like': c_to_f(feels_like) if feels_like is not None else None,
        'temp_c':       round(temp) if temp is not None else None,
        'temp_f':       c_to_f(temp) if temp is not None else None,
        'feels_like_c': round(feels_like) if feels_like is not None else None,
        'feels_like_f': c_to_f(feels_like) if feels_like is not None else None,
        'icon':       weather_info['icon'],
        'label':      weather_info['label'],
        'sunrise':    sunrise,
        'sunset':     sunset,
        'greeting':   _greeting('{name}'),  # placeholder, frontend replaces {name}
        'tomorrow': None if tmr_max_c is None else {
            'wmo': tmr_code,
            'date':   tmr_date,
            'high_c': round(tmr_max_c),
            'high_f': c_to_f(tmr_max_c),
            'low_c':  round(tmr_min_c) if tmr_min_c is not None else None,
            'low_f':  c_to_f(tmr_min_c) if tmr_min_c is not None else None,
            'icon':   tmr_info['icon'],
            'label':  tmr_info['label'],
        },
    }

    _cache['data'] = result
    _cache['ts']   = now
    return jsonify({'ok': True, **result})


@weather_bp.route('/api/weather/history')
def get_weather_history():
    """Rolling 30-day temperature chart: 23 past days + today + 7 forecast.
    One call to Open-Meteo (forecast API with past_days). Cached 1h."""
    now = time.time()
    if _hist_cache['data'] and now - _hist_cache['ts'] < HIST_CACHE_TTL:
        return jsonify({'ok': True, **_hist_cache['data']})

    url = (
        f'https://api.open-meteo.com/v1/forecast?'
        f'latitude={LAT}&longitude={LON}'
        f'&daily=temperature_2m_max,temperature_2m_min,weather_code'
        f'&timezone=America/Chicago'
        f'&past_days={PAST_DAYS}&forecast_days={FORECAST_DAYS}'
    )
    try:
        resp = urlopen(url, timeout=5)
        data = json.loads(resp.read().decode())
    except Exception as e:
        if _hist_cache['data']:
            return jsonify({'ok': True, **_hist_cache['data'], 'stale': True})
        return jsonify({'ok': False, 'error': str(e)}), 502

    daily = data.get('daily') or {}
    times = daily.get('time') or []
    hi_c  = daily.get('temperature_2m_max') or []
    lo_c  = daily.get('temperature_2m_min') or []
    codes = daily.get('weather_code') or []

    def c_to_f(c):
        return None if c is None else round(c * 9 / 5 + 32)

    today = time.strftime('%Y-%m-%d', time.localtime())
    points = []
    for i, d in enumerate(times):
        points.append({
            'date':  d,
            'hi_c':  round(hi_c[i], 1) if i < len(hi_c) and hi_c[i] is not None else None,
            'hi_f':  c_to_f(hi_c[i])  if i < len(hi_c) else None,
            'lo_c':  round(lo_c[i], 1) if i < len(lo_c) and lo_c[i] is not None else None,
            'lo_f':  c_to_f(lo_c[i])  if i < len(lo_c) else None,
            'wmo':   codes[i] if i < len(codes) else None,
            'is_forecast': d > today,
            'is_today':    d == today,
        })

    result = {'city': 'St. Louis', 'today': today, 'points': points}
    _hist_cache['data'] = result
    _hist_cache['ts']   = now
    return jsonify({'ok': True, **result})
