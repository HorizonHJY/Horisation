"""Pure calendar maths for repeating memos (Backend/Service/recurrence.py).

Run:  /opt/homebrew/bin/python3.11 -m pytest tests/test_recurrence.py -q

Table-driven: every case pins due, rule and today and states the expected
next due date. Dates are plain datetime.date values, so month ends, leap
days and the Chicago DST switch days (2026-03-08, 2026-11-01) must come out
exact with no offset.
"""

import os
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Service.recurrence import (   # noqa: E402
    advance_due, normalize_repeat, parse_days, format_days,
)

D = date.fromisoformat


# ── days: every N days, anchored on the original due date ────────────────────

@pytest.mark.parametrize('due, interval, today, expected', [
    # daily
    ('2026-12-10', 1, '2026-12-10', '2026-12-11'),
    # every 3 days, finished on time
    ('2026-12-10', 3, '2026-12-10', '2026-12-13'),
    # every 30 days
    ('2026-12-10', 30, '2026-12-10', '2027-01-09'),
    # month end: Jan 30 + 3 -> Feb 2
    ('2026-01-30', 3, '2026-01-30', '2026-02-02'),
    # Jan 31 daily -> Feb 1 (no "Feb 31")
    ('2026-01-31', 1, '2026-01-31', '2026-02-01'),
    # year end
    ('2026-12-31', 1, '2026-12-31', '2027-01-01'),
    # leap year: Feb 28 2028 + 1 -> Feb 29
    ('2028-02-28', 1, '2028-02-28', '2028-02-29'),
    # non-leap: Feb 28 2026 + 1 -> Mar 1
    ('2026-02-28', 1, '2026-02-28', '2026-03-01'),
    # DST spring forward (Chicago 2026-03-08): day before, on, after
    ('2026-03-07', 1, '2026-03-07', '2026-03-08'),
    ('2026-03-08', 1, '2026-03-08', '2026-03-09'),
    ('2026-03-09', 1, '2026-03-09', '2026-03-10'),
    # DST fall back (Chicago 2026-11-01)
    ('2026-10-31', 1, '2026-10-31', '2026-11-01'),
    ('2026-11-01', 1, '2026-11-01', '2026-11-02'),
    # completed early (today < due): next is still due + interval
    ('2026-12-20', 7, '2026-12-10', '2026-12-27'),
])
def test_days_advance(due, interval, today, expected):
    assert advance_due(D(due), 'days', interval, None, D(today)) == D(expected)


def test_days_overdue_skips_to_today_or_later_on_the_same_rhythm():
    # Daily task due Dec 1, completed two weeks late on Dec 15: one row for today.
    assert advance_due(D('2026-12-01'), 'days', 1, None, D('2026-12-15')) == D('2026-12-15')
    # Every 3 days from Dec 1 (anchor): Dec 4, 7, 10, 13, 16. Completed Dec 15 -> Dec 16.
    nxt = advance_due(D('2026-12-01'), 'days', 3, None, D('2026-12-15'))
    assert nxt == D('2026-12-16')
    assert (nxt - D('2026-12-01')).days % 3 == 0          # congruent with the anchor
    # Exactly on a cycle day: Dec 13 is an occurrence, today Dec 13 -> Dec 13 (>= today).
    assert advance_due(D('2026-12-01'), 'days', 3, None, D('2026-12-13')) == D('2026-12-13')


# ── weekdays: fixed weekday set, every N weeks (weeks start Monday) ──────────

MWF = [1, 3, 5]


@pytest.mark.parametrize('due, interval, days, today, expected', [
    # Mon -> Wed -> Fri -> next Mon (2026-12-07 is a Monday)
    ('2026-12-07', 1, MWF, '2026-12-07', '2026-12-09'),
    ('2026-12-09', 1, MWF, '2026-12-09', '2026-12-11'),
    ('2026-12-11', 1, MWF, '2026-12-11', '2026-12-14'),
    # Sunday only -> next Sunday
    ('2026-12-13', 1, [7], '2026-12-13', '2026-12-20'),
    # every 2 weeks on Mon/Wed, Wed -> Monday two weeks later (not next week's Monday)
    ('2026-12-09', 2, [1, 3], '2026-12-09', '2026-12-21'),
    # every 2 weeks on Mon/Wed/Fri, Wed -> Fri of the same (active) week
    ('2026-12-09', 2, MWF, '2026-12-09', '2026-12-11'),
    # every 2 weeks, Mon -> Wed same week (still inside the active week)
    ('2026-12-07', 2, MWF, '2026-12-07', '2026-12-09'),
    # month end / year end crossing
    ('2026-12-30', 1, MWF, '2026-12-30', '2027-01-01'),
    # DST switch Sunday 2026-03-08 and 2026-11-01 with a Sunday rule
    ('2026-03-01', 1, [7], '2026-03-01', '2026-03-08'),
    ('2026-03-08', 1, [7], '2026-03-08', '2026-03-15'),
    ('2026-10-25', 1, [7], '2026-10-25', '2026-11-01'),
    ('2026-11-01', 1, [7], '2026-11-01', '2026-11-08'),
    # unsorted input is tolerated
    ('2026-12-07', 1, [5, 1, 3], '2026-12-07', '2026-12-09'),
])
def test_weekdays_advance(due, interval, days, today, expected):
    assert advance_due(D(due), 'weekdays', interval, days, D(today)) == D(expected)


def test_weekdays_overdue_jumps_to_first_match_on_or_after_today():
    # MWF due Mon Dec 7, completed Thu Dec 17: Wed Dec 9 / Fri 11 / Mon 14 / Wed 16 are
    # all past; Fri Dec 18 is the first >= today.
    assert advance_due(D('2026-12-07'), 'weekdays', 1, MWF, D('2026-12-17')) == D('2026-12-18')
    # Today is itself a match -> today.
    assert advance_due(D('2026-12-07'), 'weekdays', 1, MWF, D('2026-12-16')) == D('2026-12-16')
    # Months overdue, every 2 weeks: still lands on a Monday/Wed/Fri of an active week.
    nxt = advance_due(D('2026-01-05'), 'weekdays', 2, MWF, D('2026-12-10'))   # Jan 5 2026 is a Monday
    assert nxt >= D('2026-12-10') and nxt.isoweekday() in MWF
    # Active weeks are Jan 5, Jan 19, ... every 14 days: week offset must be even.
    assert ((nxt - D('2026-01-05')).days // 7) % 2 == 0
    assert nxt == D('2026-12-11')      # week of Dec 7 is 48 weeks on: active; Fri is the first >= Thu
    # Same rule but today falls in an inactive week: skip to the next active Monday.
    assert advance_due(D('2026-01-05'), 'weekdays', 2, MWF, D('2026-12-15')) == D('2026-12-21')


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        advance_due(D('2026-12-10'), 'monthly', 1, None, D('2026-12-10'))


# ── repeat_days (de)serialisation ────────────────────────────────────────────

@pytest.mark.parametrize('raw, expected', [
    ('1,3,5', [1, 3, 5]), ('5,1,3', [1, 3, 5]), ([7], [7]), (['1', '2'], [1, 2]),
    ('', None), ([], None), (None, None), ('0,1', None), ('8', None), ('1,1', None),
    ([1, 1], None), ('a', None), ([True], None), (3, None), ([1.5], None),
])
def test_parse_days(raw, expected):
    assert parse_days(raw) == expected


def test_format_days_roundtrip():
    assert format_days([5, 1, 3]) == '1,3,5'
    assert format_days(None) is None
    assert format_days([]) is None
    assert parse_days(format_days([2, 4])) == [2, 4]


# ── normalize_repeat ─────────────────────────────────────────────────────────

def test_normalize_none_resets_interval_and_days():
    assert normalize_repeat({'repeat_kind': 'none', 'repeat_interval': 9, 'repeat_days': [1]}, None) \
        == (None, ('none', 1, None))
    assert normalize_repeat({}, None) == (None, ('none', 1, None))
    assert normalize_repeat({'repeat_kind': None}, '2026-12-10') == (None, ('none', 1, None))


@pytest.mark.parametrize('payload, due, code', [
    ({'repeat_kind': 'monthly'}, '2026-12-10', 'BAD_REPEAT'),
    ({'repeat_kind': 3}, '2026-12-10', 'BAD_REPEAT'),
    ({'repeat_kind': 'days'}, None, 'REPEAT_NEEDS_DATE'),
    ({'repeat_kind': 'weekdays', 'repeat_days': [4]}, '', 'REPEAT_NEEDS_DATE'),
    ({'repeat_kind': 'days', 'repeat_interval': 0}, '2026-12-10', 'BAD_REPEAT_INTERVAL'),
    ({'repeat_kind': 'days', 'repeat_interval': 366}, '2026-12-10', 'BAD_REPEAT_INTERVAL'),
    ({'repeat_kind': 'days', 'repeat_interval': 'x'}, '2026-12-10', 'BAD_REPEAT_INTERVAL'),
    ({'repeat_kind': 'days', 'repeat_interval': True}, '2026-12-10', 'BAD_REPEAT_INTERVAL'),
    ({'repeat_kind': 'weekdays', 'repeat_interval': 53, 'repeat_days': [4]}, '2026-12-10', 'BAD_REPEAT_INTERVAL'),
    ({'repeat_kind': 'weekdays'}, '2026-12-10', 'BAD_REPEAT_DAYS'),
    ({'repeat_kind': 'weekdays', 'repeat_days': []}, '2026-12-10', 'BAD_REPEAT_DAYS'),
    ({'repeat_kind': 'weekdays', 'repeat_days': [0, 4]}, '2026-12-10', 'BAD_REPEAT_DAYS'),
    ({'repeat_kind': 'weekdays', 'repeat_days': [4, 4]}, '2026-12-10', 'BAD_REPEAT_DAYS'),
    ({'repeat_kind': 'weekdays', 'repeat_days': 'mon'}, '2026-12-10', 'BAD_REPEAT_DAYS'),
    # 2026-12-10 is a Thursday (4); a Mon/Wed/Fri rule does not contain it.
    ({'repeat_kind': 'weekdays', 'repeat_days': [1, 3, 5]}, '2026-12-10', 'REPEAT_DATE_NOT_IN_DAYS'),
])
def test_normalize_rejects(payload, due, code):
    assert normalize_repeat(payload, due) == (code, None)


def test_normalize_accepts_and_normalises():
    assert normalize_repeat({'repeat_kind': 'days'}, '2026-12-10') == (None, ('days', 1, None))
    assert normalize_repeat({'repeat_kind': 'days', 'repeat_interval': '14', 'repeat_days': [1]},
                            '2026-12-10') == (None, ('days', 14, None))
    assert normalize_repeat({'repeat_kind': 'weekdays', 'repeat_days': [5, 4, 1]}, '2026-12-10') \
        == (None, ('weekdays', 1, '1,4,5'))
    assert normalize_repeat({'repeat_kind': 'weekdays', 'repeat_days': '4', 'repeat_interval': 52},
                            '2026-12-10') == (None, ('weekdays', 52, '4'))


# ── months: every N months on one day of the month ───────────────────────────

@pytest.mark.parametrize('due, interval, day, today, expected', [
    ('2026-12-10', 1, 10, '2026-12-10', '2027-01-10'),
    # the 31st: a short month uses its last day, the next one goes back
    ('2027-01-31', 1, 31, '2027-01-31', '2027-02-28'),
    ('2027-02-28', 1, 31, '2027-02-28', '2027-03-31'),
    ('2027-03-31', 1, 31, '2027-03-31', '2027-04-30'),
    # yearly, and a leap day
    ('2026-12-31', 12, 31, '2026-12-31', '2027-12-31'),
    ('2028-02-29', 12, 29, '2028-02-29', '2029-02-28'),
    ('2031-02-28', 12, 29, '2031-02-28', '2032-02-29'),
    # three months late: the next one not in the past, today counts
    ('2026-09-15', 1, 15, '2026-12-16', '2027-01-15'),
    ('2026-09-15', 1, 15, '2026-12-15', '2026-12-15'),
    # early
    ('2026-12-20', 1, 20, '2026-12-01', '2027-01-20'),
])
def test_months_advance(due, interval, day, today, expected):
    assert advance_due(D(due), 'months', interval, [day], D(today)) == D(expected)


@pytest.mark.parametrize('days, due, stored', [
    (None, '2026-12-31', '31'),        # new: anchored on its own date
    ([31], '2027-02-28', '31'),        # editing the February one keeps the 31st
    ([31], '2027-02-15', '15'),        # a moved date starts a new rhythm
    ([1, 3], '2026-12-07', '7'),       # weekdays left over from a weekly rule
    ('junk', '2026-12-07', '7'),
])
def test_months_anchor(days, due, stored):
    payload = {'repeat_kind': 'months', 'repeat_interval': 1, 'repeat_days': days}
    assert normalize_repeat(payload, due) == (None, ('months', 1, stored))


def test_months_interval_limit():
    assert normalize_repeat({'repeat_kind': 'months', 'repeat_interval': 13}, '2026-12-07')[0] == 'BAD_REPEAT_INTERVAL'
    assert normalize_repeat({'repeat_kind': 'months'}, None)[0] == 'REPEAT_NEEDS_DATE'
