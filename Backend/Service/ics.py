"""Small RFC 5545 date-only calendar writer, shared by birthday exports."""
from datetime import datetime, timedelta, timezone


def escape(value):
    return str(value or '').replace('\\', '\\\\').replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\\n').replace(';', '\\;').replace(',', '\\,')


def fold75(line):
    """Fold at UTF-8 character boundaries; continuation space counts as a byte."""
    parts, part, size = [], '', 0
    for char in line:
        width = len(char.encode('utf-8'))
        if size + width > 75:
            parts.append(part)
            part, size = ' ', 1
        part += char
        size += width
    return '\r\n'.join(parts + [part])


def _event(uid, day, summary, desc, yearly):
    lines = ['BEGIN:VEVENT', f'UID:{escape(uid)}',
             'DTSTAMP:' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
             'DTSTART;VALUE=DATE:' + day.strftime('%Y%m%d'),
             'DTEND;VALUE=DATE:' + (day + timedelta(days=1)).strftime('%Y%m%d'),
             'SUMMARY:' + escape(summary), 'DESCRIPTION:' + escape(desc)]
    if yearly:
        lines.append('RRULE:FREQ=YEARLY')
    for trigger in ('-PT15H', 'PT9H'):
        lines.extend(['BEGIN:VALARM', 'ACTION:DISPLAY', 'DESCRIPTION:' + escape(summary),
                      'TRIGGER:' + trigger, 'END:VALARM'])
    return lines + ['END:VEVENT']


def yearly_event(uid, date, summary, desc=''):
    return _event(uid, date, summary, desc, True)


def single_day_event(uid, date, summary, desc=''):
    return _event(uid, date, summary, desc, False)


def build_calendar(events, name='Arch Bay Birthdays'):
    lines = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//Arch Bay//Birthdays//EN',
             'CALSCALE:GREGORIAN', 'X-WR-CALNAME:' + escape(name)]
    for event in events:
        lines.extend(event)
    return '\r\n'.join(fold75(line) for line in lines + ['END:VCALENDAR']) + '\r\n'
