"""
recurrence.py
Pure calendar maths for repeating memos (Apple-Calendar style).

Three kinds of repeat exist:
  days      every N days (N = 1 is "daily"), anchored on the original due date
  weekdays  every N weeks on a fixed set of ISO weekdays (1 = Mon … 7 = Sun)
  months    every N months on one day of the month (12 = yearly); a month
            without that day uses its last one, and the next goes back to it

Everything here works on `datetime.date` plus `timedelta`, never on a
timezone-aware datetime, so month ends, Feb 29 and the two DST switch days
produce no drift. "Today" is passed in by the caller (the Chicago calendar
date); it is only used as a floor so a task completed late produces one next
occurrence that is not already in the past.
"""

from calendar import monthrange
from datetime import date, timedelta

REPEAT_KINDS = ('none', 'days', 'weekdays', 'months')
MAX_INTERVAL = {'days': 365, 'weekdays': 52, 'months': 12}
_MAX_DAY = {'weekdays': 7, 'months': 31}

_WEEK = timedelta(days=7)


# ── repeat_days (de)serialisation ────────────────────────────────────────────

def parse_days(value, kind='weekdays'):
    """Return a sorted, de-duplicated list of ISO weekdays (for `months`: days
    of the month), or None when the shape is wrong (empty, non-integer, out of
    range, or a duplicate) or the kind has no days.

    Accepts a list of ints / digit strings or a comma-separated string, which
    is how the column stores it ("1,3,5").
    """
    top = _MAX_DAY.get(kind)
    if value is None or top is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(',') if p.strip()]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        return None
    if not parts:
        return None
    out = []
    for p in parts:
        if isinstance(p, bool):
            return None
        if isinstance(p, str):
            if not p.isdigit():
                return None
            p = int(p)
        if not isinstance(p, int) or p < 1 or p > top:
            return None
        if p in out:
            return None
        out.append(p)
    return sorted(out)


def format_days(days):
    """Inverse of parse_days: [1, 3, 5] -> '1,3,5'. None stays None."""
    if not days:
        return None
    return ','.join(str(d) for d in sorted(set(days)))


# ── payload validation ───────────────────────────────────────────────────────

def _as_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def normalize_repeat(payload, due_date):
    """Validate the repeat fields of a memo payload.

    Returns (error_code, None) or (None, (kind, interval, days_str)) where the
    tuple is ready to be stored. `due_date` is the effective due date string
    (YYYY-MM-DD) after merging the request with the stored row, or None.

    Codes: BAD_REPEAT, REPEAT_NEEDS_DATE, BAD_REPEAT_INTERVAL, BAD_REPEAT_DAYS,
    REPEAT_DATE_NOT_IN_DAYS.
    """
    kind = payload.get('repeat_kind', 'none')
    if kind is None or kind == '':
        kind = 'none'
    if not isinstance(kind, str) or kind not in REPEAT_KINDS:
        return 'BAD_REPEAT', None
    if kind == 'none':
        # Interval and days are ignored and normalised so a row that stops
        # repeating never keeps stale settings around.
        return None, ('none', 1, None)
    if not due_date:
        return 'REPEAT_NEEDS_DATE', None

    interval = payload.get('repeat_interval', 1)
    if interval is None or interval == '':
        interval = 1
    interval = _as_int(interval)
    if interval is None or interval < 1 or interval > MAX_INTERVAL[kind]:
        return 'BAD_REPEAT_INTERVAL', None

    if kind == 'days':
        return None, ('days', interval, None)

    days = parse_days(payload.get('repeat_days'), kind)
    try:
        due = date.fromisoformat(str(due_date)[:10])
    except ValueError:
        return 'REPEAT_NEEDS_DATE', None
    if kind == 'months':
        # Keep the day the rhythm started on while the date still agrees with
        # it (the 31st, shown on Feb 28); any other date starts a new one.
        if not days or len(days) > 1 or _in_month(due, days[0]) != due:
            days = [due.day]
        return None, ('months', interval, format_days(days))
    if not days:
        return 'BAD_REPEAT_DAYS', None
    if due.isoweekday() not in days:
        return 'REPEAT_DATE_NOT_IN_DAYS', None
    return None, ('weekdays', interval, format_days(days))


# ── advancing ────────────────────────────────────────────────────────────────

def _week_start(d):
    """Monday of the ISO week containing d."""
    return d - timedelta(days=d.isoweekday() - 1)


def _next_weekday_occurrence(d, interval, days):
    """First date strictly after d that falls on one of `days`, where weeks are
    counted from the Monday of d's week and only every `interval`-th week is
    active. d itself is assumed to lie in an active week.
    """
    wd = d.isoweekday()
    later = [x for x in days if x > wd]
    if later:
        return d + timedelta(days=later[0] - wd)
    return _week_start(d) + _WEEK * interval + timedelta(days=days[0] - 1)


def _in_month(d, day):
    """`day` in d's month, or the month's last day when it has no such day."""
    return d.replace(day=min(day, monthrange(d.year, d.month)[1]))


def advance_due(due, kind, interval, days, today):
    """Return the due date of the next occurrence after `due`.

    due      datetime.date of the occurrence being completed
    kind     'days' | 'weekdays' | 'months'
    interval int >= 1
    days     list of ISO weekdays, or [day of the month] for months
    today    datetime.date floor; the result is always >= today

    The rhythm stays anchored on `due`: a daily task finished a week late
    yields today's occurrence (or the next one on the cycle), never a run of
    back-filled overdue rows.
    """
    if kind == 'days':
        step = timedelta(days=interval)
        nxt = due + step
        if nxt < today:
            missed = (today - nxt).days
            nxt += step * ((missed + interval - 1) // interval)
        return nxt

    if kind == 'weekdays':
        days = sorted(set(days))
        nxt = _next_weekday_occurrence(due, interval, days)
        if nxt < today:
            # Skip whole cycles arithmetically (keeps the weekday), then walk
            # the last few steps so the floor is respected exactly.
            cycle = _WEEK * interval
            behind = (today - nxt).days // (7 * interval)
            if behind:
                nxt += cycle * behind
            while nxt < today:
                nxt = _next_weekday_occurrence(nxt, interval, days)
        return nxt

    if kind == 'months':
        day = days[0] if days else due.day
        nxt = due
        while nxt == due or nxt < today:
            y, m = divmod(nxt.year * 12 + nxt.month - 1 + interval, 12)
            nxt = _in_month(date(y, m + 1, 1), day)
        return nxt

    raise ValueError(f'cannot advance repeat kind {kind!r}')
