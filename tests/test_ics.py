"""Byte-level iCalendar conformance and owner-only birthday export contracts."""
from datetime import date, timedelta

import pytest
from Backend.Service import ics
from Backend.Controller import birthdays_db as db
from tests.test_birthdays import client, create


def unfold(body):
    return body.decode('utf-8').replace('\r\n ', '')


def test_escaping_and_utf8_fold75():
    text = '朋友,半角;换行\nback\\slash\r\n下一行' * 10
    escaped = ics.escape(text)
    assert '\\,' in escaped and '\\;' in escaped and '\\n' in escaped and '\\\\' in escaped
    folded = ics.fold75('SUMMARY:' + escaped)
    assert all(len(line.encode('utf-8')) <= 75 for line in folded.split('\r\n'))
    assert folded.replace('\r\n ', '') == 'SUMMARY:' + escaped
    assert all(line.startswith(' ') for line in folded.split('\r\n')[1:])


def test_single_day_event_and_calendar():
    event = ics.single_day_event('stable-id', date(2026, 12, 31), 'A, B; C\nD', 'Note')
    body = ics.build_calendar([event])
    assert 'DTSTART;VALUE=DATE:20261231\r\n' in body
    assert 'DTEND;VALUE=DATE:20270101\r\n' in body
    assert 'RRULE' not in body
    assert 'SUMMARY:A\\, B\\; C\\nD' in body
    assert body.count('BEGIN:VALARM') == 2
    assert 'TRIGGER:-PT15H' in body and 'TRIGGER:PT9H' in body
    assert 'DTSTAMP:' in body and 'TZID' not in body
    assert body.endswith('END:VCALENDAR\r\n')
    assert '\n' not in body.replace('\r\n', '')


def test_solar_export_and_uid_stability(client):
    row = create(client, name='朋友, A; B\nhello', note='Some, note; 中文' * 12)
    url = f"/api/birthdays/{row['id']}.ics"
    response = client.get(url)
    assert response.status_code == 200
    assert response.content_type == 'text/calendar; charset=utf-8'
    assert response.headers['Content-Disposition'].startswith('attachment;')
    assert response.headers['Cache-Control'] == 'private, no-store'
    body = unfold(response.data)
    assert body.count('BEGIN:VEVENT') == 1 and body.count('BEGIN:VALARM') == 2
    assert 'RRULE:FREQ=YEARLY' in body and 'DTSTART;VALUE=DATE:20260110' in body
    uid = f"UID:birthday-{row['id']}@horizonyhj.com"
    assert uid in body and uid in unfold(client.get(url).data)
    assert '朋友\\, A\\; B\\nhello' in body
    assert all(len(line) <= 75 for line in response.data.split(b'\r\n'))


@pytest.mark.parametrize('today,expected', [(date(2026, 1, 1), '20260228'),
    (date(2028, 1, 1), '20280228'), (date(2028, 2, 29), '20290228')])
def test_feb29_export_observed_on_feb28(client, monkeypatch, today, expected):
    monkeypatch.setattr(db, 'chicago_today', lambda: today)
    row = create(client, solar_month=2, solar_day=29, solar_year=2000)
    body = unfold(client.get(f"/api/birthdays/{row['id']}.ics").data)
    assert 'DTSTART;VALUE=DATE:' + expected in body
    assert 'February 29 birthday; observed on February 28.' .replace(';', '\\;') in body


def test_lunar_export_ten_annual_instances_and_no_rrule(client):
    row = client.post('/api/birthdays', json=dict(name='小月', calendar='lunar', lunar_month=6,
                      lunar_day=30, lunar_leap=1)).json['birthday']
    body = unfold(client.get(f"/api/birthdays/{row['id']}.ics").data)
    assert body.count('BEGIN:VEVENT') == 10
    assert body.count('BEGIN:VALARM') == 20 and 'RRULE' not in body
    assert '(农历闰六月三十)' in body and '每年需重新导入以延长' in body
    today = db.chicago_today()
    for _ in range(10):
        occurrence = db.next_occurrence(row, today)
        assert 'DTSTART;VALUE=DATE:' + occurrence.strftime('%Y%m%d') in body
        assert f"UID:birthday-{row['id']}-{occurrence.year}-lunar{db.lunar_year_of(occurrence)}@horizonyhj.com" in body
        today = occurrence + timedelta(days=1)


def test_all_export_private_and_alias(client):
    solar = create(client)
    lunar = client.post('/api/birthdays', json=dict(name='Moon', calendar='lunar', lunar_month=8,
                      lunar_day=15)).json['birthday']
    client.as_user('b')
    other = create(client, name='Private bob')
    client.as_user('a')
    for path in ('/api/birthdays.ics', '/api/birthdays/.ics'):
        body = unfold(client.get(path).data)
        assert body.count('BEGIN:VEVENT') == 11
        assert solar['id'] in body and lunar['id'] in body and other['id'] not in body
        assert 'X-WR-CALNAME:Arch Bay Birthdays' in body
    assert client.get(f"/api/birthdays/{other['id']}.ics").status_code == 404


def test_empty_and_unconvertible_export(client, monkeypatch):
    assert 'BEGIN:VEVENT' not in unfold(client.get('/api/birthdays.ics').data)
    row = client.post('/api/birthdays', json=dict(name='Moon', calendar='lunar', lunar_month=8,
                      lunar_day=15)).json['birthday']
    monkeypatch.setattr(db, 'lunar_to_solar', lambda *args: None)
    assert 'BEGIN:VEVENT' not in unfold(client.get(f"/api/birthdays/{row['id']}.ics").data)


def test_twelfth_month_uid_unique_and_stable_across_reimports(client, monkeypatch):
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2026, 12, 1))
    row = client.post('/api/birthdays', json=dict(name='Winter', calendar='lunar',
                      lunar_month=12, lunar_day=1)).json['birthday']
    url = f"/api/birthdays/{row['id']}.ics"
    first = unfold(client.get(url).data)
    uids = [line for line in first.split('\r\n') if line.startswith('UID:')]
    assert len(uids) == len(set(uids)) == 10
    assert 'DTSTART;VALUE=DATE:20270108' in first
    assert 'DTSTART;VALUE=DATE:20271228' in first
    stable_uid = f"UID:birthday-{row['id']}-2027-lunar2027@horizonyhj.com"
    assert stable_uid in first
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2027, 2, 1))
    assert stable_uid in unfold(client.get(url).data)
