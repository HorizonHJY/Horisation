"""English-only curated places in market.db; only Horizon writes via the API."""
import math
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit

from sqlalchemy import Column, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import declarative_base, sessionmaker

from .market_db import engine

Base = declarative_base()
Session = sessionmaker(bind=engine)

PLACE_CATEGORIES = [
    {'slug': 'restaurant', 'label': 'Restaurants', 'label_zh': '餐厅', 'icon': 'utensils'},
    {'slug': 'trail', 'label': 'Trails', 'label_zh': '步道', 'icon': 'person-hiking'},
    {'slug': 'guide', 'label': 'Guides', 'label_zh': '经验', 'icon': 'book-open'},
]
CUISINES = [
    {'slug': slug, 'label': en, 'label_zh': zh} for slug, en, zh in [
        ('chinese', 'Chinese', '中餐'), ('japanese', 'Japanese', '日料'),
        ('korean', 'Korean', '韩餐'), ('thai_viet', 'Thai & Vietnamese', '泰越'),
        ('american', 'American', '美式'), ('mexican', 'Mexican', '墨西哥'),
        ('italian', 'Italian', '意式'), ('brunch', 'Brunch & Café', '早午餐咖啡'),
        ('dessert', 'Dessert & Drinks', '甜品饮品'), ('other', 'Other', '其他'),
    ]
]


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Place(Base):
    __tablename__ = 'places'
    __table_args__ = (Index('ix_places_category_sort', 'category', 'sort_order'),)

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    category = Column(String(20), nullable=False)
    cuisine = Column(String(20))
    title = Column(String(80), nullable=False)
    subtitle = Column(String(80), nullable=False, default='')
    summary = Column(String(200), nullable=False, default='')
    body = Column(Text, nullable=False, default='')
    cover_url = Column(Text)
    cover_key = Column(Text)
    link_url = Column(String(500), nullable=False, default='')
    address = Column(String(200), nullable=False, default='')
    price_level = Column(Integer)
    rating = Column(Float)
    distance_km = Column(Float)
    duration_min = Column(Integer)
    difficulty = Column(String(10))
    sort_order = Column(Integer, nullable=False, default=0, server_default='0')
    published = Column(Integer, nullable=False, default=1, server_default='1')
    created_by = Column(String(100), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_now)
    updated_at = Column(DateTime, nullable=False, default=_now)


def init_places_db():
    Base.metadata.create_all(engine)


class PlaceError(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


def _serialize(row):
    result = {c.name: getattr(row, c.name) for c in Place.__table__.columns}
    result.pop('cover_key', None)
    for key in ('created_at', 'updated_at'):
        result[key] = result[key].isoformat() + 'Z'
    return result


TEXT_LIMITS = {'title': 80, 'subtitle': 80, 'summary': 200, 'body': None,
               'link_url': 500, 'address': 200}
NUMBER_RULES = {'price_level': (1, 4, True), 'rating': (0, 5, False),
                'distance_km': (0, None, False), 'duration_min': (0, 2147483647, True),
                'sort_order': (-2147483648, 2147483647, True)}
EDITABLE = set(TEXT_LIMITS) | set(NUMBER_RULES) | {'category', 'cuisine', 'difficulty', 'published'}


def _validate(data):
    if data.get('category') not in [c['slug'] for c in PLACE_CATEGORIES]:
        raise PlaceError('BAD_CATEGORY', 'Choose a valid category.')
    cuisine = data.get('cuisine')
    if ((data['category'] == 'restaurant' and cuisine not in [c['slug'] for c in CUISINES])
            or (data['category'] != 'restaurant' and cuisine is not None)):
        raise PlaceError('BAD_CUISINE', 'Cuisine is required only for restaurants.')
    for key, limit in TEXT_LIMITS.items():
        value = data.get(key, '')
        if not isinstance(value, str) or (limit and len(value.strip()) > limit):
            raise PlaceError('BAD_PLACE', 'Check the text fields and their length limits.')
        data[key] = value.strip()
    if not data['title']:
        raise PlaceError('BAD_PLACE', 'Title is required.')
    url = data['link_url']
    if url:
        try:
            parsed = urlsplit(url)
            valid = (parsed.scheme in ('http', 'https') and parsed.hostname
                     and not any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
                     and '\\' not in url)
            parsed.port  # Validate malformed / out-of-range ports too.
        except ValueError:
            valid = False
        if not valid:
            raise PlaceError('BAD_URL', 'Use a valid http or https URL.')
    for key, (minimum, maximum, whole) in NUMBER_RULES.items():
        value = data.get(key, 0 if key == 'sort_order' else None)
        if value is None and key != 'sort_order':
            data[key] = None
            continue
        try:
            finite = isinstance(value, (int, float)) and math.isfinite(value)
        except OverflowError:
            finite = False
        if (isinstance(value, bool) or not finite or value < minimum
                or (maximum is not None and value > maximum)
                or (whole and value != int(value))
                or (key == 'rating' and value * 2 != int(value * 2))):
            raise PlaceError('BAD_PLACE', 'Check the numeric fields and their ranges.')
        data[key] = int(value) if whole else value
    if data.get('difficulty') not in (None, 'easy', 'moderate', 'hard'):
        raise PlaceError('BAD_PLACE', 'Choose a valid difficulty.')
    published = data.get('published', 1)
    if not isinstance(published, (int, bool)) or published not in (0, 1):
        raise PlaceError('BAD_PLACE', 'Published must be 0 or 1.')
    data['published'] = int(published)
    return {key: value for key, value in data.items() if key in EDITABLE}


def _require(s, place_id):
    row = s.get(Place, place_id)
    if not row:
        raise PlaceError('PLACE_NOT_FOUND', 'Place not found.', 404)
    return row


def list_places(is_horizon=False):
    with Session() as s:
        query = s.query(Place)
        if not is_horizon:
            query = query.filter(Place.published == 1)
        return [_serialize(row) for row in query.order_by(Place.sort_order.asc(), Place.created_at.desc()).all()]


def get_place(place_id, is_horizon=False):
    with Session() as s:
        row = _require(s, place_id)
        if not row.published and not is_horizon:
            raise PlaceError('PLACE_NOT_FOUND', 'Place not found.', 404)
        return _serialize(row)


def create_place(payload, created_by):
    data = _validate(dict(payload))
    with Session() as s:
        row = Place(**data, created_by=created_by)
        s.add(row)
        s.commit()
        return _serialize(row)


def update_place(place_id, payload):
    with Session() as s:
        row = _require(s, place_id)
        data = _validate({**{key: getattr(row, key) for key in EDITABLE},
                          **{key: value for key, value in payload.items() if key in EDITABLE}})
        for key, value in data.items():
            setattr(row, key, value)
        row.updated_at = _now()
        s.commit()
        return _serialize(row)


def delete_place(place_id):
    with Session() as s:
        row = _require(s, place_id)
        old_key = row.cover_key
        s.delete(row)
        s.commit()
        return old_key


def set_place_cover(place_id, key, url):
    with Session() as s:
        row = _require(s, place_id)
        old_key = row.cover_key
        row.cover_key, row.cover_url, row.updated_at = key, url, _now()
        s.commit()
        return old_key
