"""Known Chinese calendar dates and anniversary fallback rules."""
from datetime import date

import pytest
from Backend.Service import lunar
from Backend.Controller import birthdays_db as db


@pytest.mark.parametrize('args,expected', [
    ((2025, 6, 15, True), date(2025, 8, 8)),
    ((2026, 1, 1, False), date(2026, 2, 17)),
    ((2025, 12, 29, False), date(2026, 2, 16)),
    ((2026, 6, 15, True), date(2026, 7, 28)),
    ((2025, 6, 15, False), date(2025, 7, 9)),
    ((2026, 2, 30, False), date(2026, 4, 16)),
])
def test_known_dates_and_fallback(args, expected):
    assert lunar.lunar_to_solar(*args) == expected


def test_lunar_year_boundary():
    assert lunar.lunar_year_of(date(2026, 1, 10)) == 2025
    row = dict(calendar='lunar', lunar_month=12, lunar_day=29, lunar_leap=0)
    assert db.next_occurrence(row, date(2026, 1, 10)) == date(2026, 2, 16)
    assert db.next_occurrence(row, date(2026, 2, 17)) > date(2026, 12, 31)


def test_conversion_roundtrip_and_labels():
    birth = date(2025, 8, 8)
    assert lunar.solar_to_lunar(birth) == (2025, 6, 15, True)
    assert lunar.lunar_label_zh(6, 15, True) == '闰六月十五'
    assert lunar.lunar_label_zh(12, 30) == '腊月三十'
    assert lunar.lunar_label_en(6, 15, True) == '6/15 (leap)'


def test_all_library_exceptions_are_contained(monkeypatch):
    def fail(*args):
        raise RuntimeError('library failure')
    monkeypatch.setattr(lunar.Lunar, 'fromYmd', fail)
    assert lunar.lunar_to_solar(2026, 2, 30) is None
    monkeypatch.setattr(lunar.LunarYear, 'fromYear', fail)
    assert lunar.lunar_to_solar(2026, 6, 15, True) is None


@pytest.mark.parametrize('month,day', [(0, 1), (13, 1), (1, 0), (1, 31)])
def test_bad_dates_no_500(month, day):
    assert lunar.lunar_to_solar(2026, month, day) is None


def test_solar_leap_day_anniversary():
    row = dict(calendar='solar', solar_month=2, solar_day=29)
    assert db.next_occurrence(row, date(2026, 1, 1)) == date(2026, 2, 28)
    assert db.next_occurrence(row, date(2027, 3, 1)) == date(2028, 2, 29)
