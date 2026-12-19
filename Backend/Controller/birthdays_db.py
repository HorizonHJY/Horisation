"""Private birthday records in market.db; anniversaries are recomputed on read."""
import calendar
import uuid
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from lunar_python import Lunar
from sqlalchemy import Column, DateTime, Index, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker

from .market_db import engine
from Backend.Service.lunar import (lunar_to_solar, solar_to_lunar, lunar_year_of,
                                   lunar_label_zh, lunar_label_en)

Base = declarative_base()
Session = sessionmaker(bind=engine)


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def chicago_today():
    return datetime.now(ZoneInfo('America/Chicago')).date()


class Birthday(Base):
    __tablename__ = 'birthdays'
    __table_args__ = (Index('ix_birthdays_owner', 'owner'),)
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner = Column(String(100), nullable=False)
    name = Column(String(80), nullable=False)
    calendar = Column(String(5), nullable=False, default='solar', server_default='solar')
    solar_month = Column(Integer)
    solar_day = Column(Integer)
    solar_year = Column(Integer)
    lunar_month = Column(Integer)
    lunar_day = Column(Integer)
    lunar_leap = Column(Integer, nullable=False, default=0, server_default='0')
    note = Column(String(200))
    linked_username = Column(String(100))
    created_at = Column(DateTime, nullable=False, default=_now)
    updated_at = Column(DateTime, nullable=False, default=_now)


def init_birthdays_db():
    Base.metadata.create_all(engine)


class BirthdayError(Exception):
    def __init__(self, code='BAD_BIRTHDAY', message='Check the birthday fields.', status=400):
        super().__init__(message)
        self.code, self.status = code, status


def _integer(value, minimum, maximum, code):
    if type(value) is not int or not minimum <= value <= maximum:
        raise BirthdayError(code)
    return value


def validate(payload):
    data = {}
    for key, limit in (('name', 80), ('note', 200), ('linked_username', 100)):
        value = payload.get(key)
        if value is None and key != 'name':
            data[key] = None
        elif not isinstance(value, str) or len(value.strip()) > limit or (key == 'name' and not value.strip()):
            raise BirthdayError()
        else:
            data[key] = value.strip() or None
    kind = payload.get('calendar', 'solar')
    if kind not in ('solar', 'lunar'):
        raise BirthdayError()
    data['calendar'] = kind
    data.update(solar_month=None, solar_day=None, solar_year=None,
                lunar_month=None, lunar_day=None, lunar_leap=0)
    if kind == 'solar':
        month = _integer(payload.get('solar_month'), 1, 12, 'BAD_BIRTHDAY')
        day = _integer(payload.get('solar_day'), 1, 31, 'BAD_BIRTHDAY')
        year = payload.get('solar_year')
        if year is not None:
            _integer(year, 1, 9998, 'BAD_BIRTHDAY')
        try:
            birth = date(year if year is not None else 2000, month, day)
            data.update(solar_month=month, solar_day=day, solar_year=year)
            if year is not None:
                _, lm, ld, leap = solar_to_lunar(birth)
                data.update(lunar_month=lm, lunar_day=ld, lunar_leap=int(leap))
        except Exception as exc:
            raise BirthdayError() from exc
    else:
        month = _integer(payload.get('lunar_month'), 1, 12, 'BAD_LUNAR_DATE')
        day = _integer(payload.get('lunar_day'), 1, 30, 'BAD_LUNAR_DATE')
        leap = payload.get('lunar_leap', 0)
        if not isinstance(leap, (int, bool)) or leap not in (0, 1):
            raise BirthdayError('BAD_LUNAR_DATE')
        # lunar_year is an input/derived API field, not another stored column.
        # Legacy solar_year input in lunar mode denotes the entered lunar year.
        year = payload.get('lunar_year', payload.get('solar_year'))
        if year is not None:
            _integer(year, 1, 9998, 'BAD_LUNAR_DATE')
            try:
                solar = Lunar.fromYmd(year, -month if leap else month, day).getSolar()
                birth = date(solar.getYear(), solar.getMonth(), solar.getDay())
            except Exception as exc:
                raise BirthdayError('BAD_LUNAR_DATE') from exc
            data.update(solar_year=birth.year, solar_month=birth.month, solar_day=birth.day)
        data.update(lunar_month=month, lunar_day=day, lunar_leap=int(leap))
    return data


def _value(row, key):
    return row.get(key) if isinstance(row, dict) else getattr(row, key)


def next_occurrence(row, today):
    if _value(row, 'calendar') == 'solar':
        month, day = _value(row, 'solar_month'), _value(row, 'solar_day')
        for year in (today.year, today.year + 1):
            candidate = date(year, month, min(day, calendar.monthrange(year, month)[1]))
            if candidate >= today:
                return candidate
    else:
        year = lunar_year_of(today)
        for target in (year, year + 1):
            candidate = lunar_to_solar(target, _value(row, 'lunar_month'),
                                       _value(row, 'lunar_day'), _value(row, 'lunar_leap'))
            if candidate is not None and candidate >= today:
                return candidate
    return None


def days_until(next_date, today):
    return (next_date - today).days if next_date else None


def _birth_lunar_year(row):
    year = _value(row, 'solar_year')
    if year is None:
        return None
    # Lunar months 11/12 can extend into the following Gregorian year.
    return year - int(_value(row, 'solar_month') < _value(row, 'lunar_month'))


def turning_age(row, next_date, next_lunar_year=None):
    year = _value(row, 'solar_year')
    if year is None or next_date is None:
        return None
    if _value(row, 'calendar') == 'lunar':
        return (next_lunar_year if next_lunar_year is not None else lunar_year_of(next_date)) - _birth_lunar_year(row)
    return next_date.year - year


def labels(row, next_date, lunar_parts=None):
    result = dict(solar_label=None, lunar_label_zh=None, lunar_label_en=None)
    if next_date:
        result['solar_label'] = next_date.strftime('%m-%d')
        if _value(row, 'calendar') == 'lunar' or _value(row, 'solar_year') is not None:
            _, month, day, leap = lunar_parts or solar_to_lunar(next_date)
            result.update(lunar_label_zh=lunar_label_zh(month, day, leap),
                          lunar_label_en=lunar_label_en(month, day, leap))
    return result


def _serialize(row, today):
    data = {c.name: getattr(row, c.name) for c in Birthday.__table__.columns}
    for key in ('created_at', 'updated_at'):
        data[key] = data[key].isoformat() + 'Z'
    data['lunar_year'] = _birth_lunar_year(row)
    next_date = next_occurrence(row, today)
    lunar_parts = (solar_to_lunar(next_date) if next_date and
                   (row.calendar == 'lunar' or row.solar_year is not None) else None)
    data.update(next_date=next_date.isoformat() if next_date else None,
                days_until=days_until(next_date, today), turning_age=turning_age(row, next_date, lunar_parts[0] if lunar_parts else None),
                convertible=next_date is not None, **labels(row, next_date, lunar_parts))
    return data


def _require(session, birthday_id, owner):
    row = session.query(Birthday).filter_by(id=birthday_id, owner=owner).first()
    if row is None:
        raise BirthdayError('BIRTHDAY_NOT_FOUND', 'Birthday not found.', 404)
    return row


def list_birthdays(owner, today=None):
    today = today or chicago_today()
    with Session() as session:
        rows = [_serialize(row, today) for row in session.query(Birthday).filter_by(owner=owner).all()]
    return sorted(rows, key=lambda row: (row['days_until'] is None, row['days_until'] or 0, row['name'].casefold()))


def get_birthday(birthday_id, owner, today=None):
    with Session() as session:
        return _serialize(_require(session, birthday_id, owner), today or chicago_today())


def create_birthday(payload, owner):
    data = validate(payload)
    with Session() as session:
        row = Birthday(**data, owner=owner)
        session.add(row)
        session.commit()
        return _serialize(row, chicago_today())


def update_birthday(birthday_id, payload, owner):
    with Session() as session:
        row = _require(session, birthday_id, owner)
        data = _serialize(row, chicago_today())
        # In lunar mode a solar_year-only write still means entered lunar year.
        if 'solar_year' in payload and 'lunar_year' not in payload:
            data.pop('lunar_year', None)
        data.update(payload)
        for key, value in validate(data).items():
            setattr(row, key, value)
        row.updated_at = _now()
        session.commit()
        return _serialize(row, chicago_today())


def delete_birthday(birthday_id, owner):
    with Session() as session:
        session.delete(_require(session, birthday_id, owner))
        session.commit()
