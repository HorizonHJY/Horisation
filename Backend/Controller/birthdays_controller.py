"""Owner-only birthday CRUD and Apple-compatible downloadable calendars."""
from datetime import date

from flask import Blueprint, Response, jsonify, request
from lunar_python import LunarYear

from .auth_controller import login_required
from . import birthdays_db as db
from Backend.Service import ics
from Backend.Service.lunar import lunar_label_zh

birthdays_bp = Blueprint('birthdays', __name__, url_prefix='/api')
LUNAR_ICS_YEARS = 10


@birthdays_bp.errorhandler(db.BirthdayError)
def _birthday_error(error):
    return jsonify(ok=False, code=error.code, error=str(error)), error.status


def _body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise db.BirthdayError('INVALID_JSON', 'JSON object required.')
    return data


def _owner():
    return request.current_user['username']


@birthdays_bp.route('/birthdays', methods=['GET'], strict_slashes=False)
@login_required
def index():
    return jsonify(ok=True, birthdays=db.list_birthdays(_owner()))


@birthdays_bp.route('/birthdays', methods=['POST'], strict_slashes=False)
@login_required
def create():
    return jsonify(ok=True, birthday=db.create_birthday(_body(), _owner())), 201


@birthdays_bp.route('/birthdays/<birthday_id>', methods=['GET'])
@login_required
def detail(birthday_id):
    return jsonify(ok=True, birthday=db.get_birthday(birthday_id, _owner()))


@birthdays_bp.route('/birthdays/<birthday_id>', methods=['PUT'])
@login_required
def update(birthday_id):
    return jsonify(ok=True, birthday=db.update_birthday(birthday_id, _body(), _owner()))


@birthdays_bp.route('/birthdays/<birthday_id>', methods=['DELETE'])
@login_required
def delete(birthday_id):
    db.delete_birthday(birthday_id, _owner())
    return jsonify(ok=True)


@birthdays_bp.route('/birthdays/lunar-year/<int:year>', methods=['GET'])
@login_required
def lunar_year(year):
    if not 1 <= year <= 9998:
        raise db.BirthdayError('BAD_LUNAR_DATE')
    return jsonify(ok=True, leap_month=LunarYear.fromYear(year).getLeapMonth())


def birthday_events(row):
    if not row['convertible']:
        return []
    next_day = date.fromisoformat(row['next_date'])
    summary = row['name'] + ' — Birthday / 生日'
    desc = row.get('note') or ''
    if row['calendar'] == 'solar':
        # Always export Feb 29 as Feb 28, even when the next year is a leap year.
        if (row['solar_month'], row['solar_day']) == (2, 29):
            next_day = next_day.replace(day=28)
            if next_day < db.chicago_today():
                next_day = next_day.replace(year=next_day.year + 1)
            desc += '\nFebruary 29 birthday; observed on February 28. / 2月29日生日按2月28日导出。'
        return [ics.yearly_event(f"birthday-{row['id']}@horizonyhj.com", next_day, summary, desc)]
    summary += ' (农历' + lunar_label_zh(row['lunar_month'], row['lunar_day'], row['lunar_leap']) + ')'
    desc += '\nRe-import each year to extend the calendar. / 每年需重新导入以延长。'
    events = []
    first_lunar_year = db.lunar_year_of(next_day)
    for offset in range(LUNAR_ICS_YEARS):
        lunar_year = first_lunar_year + offset
        day = db.lunar_to_solar(lunar_year,
                               row['lunar_month'], row['lunar_day'], row['lunar_leap'])
        if day is not None:
            # Two lunar anniversaries can share one Gregorian year (twelfth month).
            events.append(ics.single_day_event(f"birthday-{row['id']}-{day.year}-lunar{lunar_year}@horizonyhj.com", day, summary, desc))
    return events


def _calendar_response(rows, filename):
    events = [event for row in rows for event in birthday_events(row)]
    response = Response(ics.build_calendar(events), content_type='text/calendar; charset=utf-8')
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    response.headers['Cache-Control'] = 'private, no-store'
    return response


@birthdays_bp.route('/birthdays/<birthday_id>.ics', methods=['GET'])
@login_required
def export_one(birthday_id):
    return _calendar_response([db.get_birthday(birthday_id, _owner())], 'birthday.ics')


@birthdays_bp.route('/birthdays.ics', methods=['GET'])
@birthdays_bp.route('/birthdays/.ics', methods=['GET'])
@login_required
def export_all():
    return _calendar_response(db.list_birthdays(_owner()), 'birthdays.ics')
