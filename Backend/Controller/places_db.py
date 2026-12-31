"""English-only curated places in market.db; only Horizon writes via the API."""
import math
import unicodedata
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, Float, Index, Integer, String, Text, inspect, text as sql_text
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

# The restaurant total, in one place: change the weights here and nowhere else.
# Relative numbers, not fractions: parts left empty drop out and the rest are
# re-weighted among themselves. The API hands them to the form's live preview.
RATING_WEIGHTS = {'rating_value': 25, 'rating_taste': 50, 'rating_portion': 25}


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
    # Retired 2026-12-25: link_url, price_level and sort_order keep their old
    # data but are no longer written, returned or used.
    link_url = Column(String(500), nullable=False, default='')
    address = Column(String(200), nullable=False, default='')
    price_level = Column(Integer)
    rating = Column(Float)
    distance_km = Column(Float)
    duration_min = Column(Integer)
    difficulty = Column(String(10))
    sort_order = Column(Integer, nullable=False, default=0, server_default='0')
    price_per_person = Column(Integer)      # whole US dollars, restaurants
    rating_value = Column(Float)            # value for money, not the price itself
    rating_taste = Column(Float)
    rating_portion = Column(Float)
    top_dishes = Column(JSON(none_as_null=True))   # up to MAX_DISHES names, in order
    published = Column(Integer, nullable=False, default=1, server_default='1')
    created_by = Column(String(100), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_now)
    updated_at = Column(DateTime, nullable=False, default=_now)


def init_places_db():
    Base.metadata.create_all(engine)
    _migrate_columns()


NEW_COLUMNS = (('price_per_person', 'INTEGER'), ('rating_value', 'FLOAT'), ('rating_taste', 'FLOAT'),
               ('rating_portion', 'FLOAT'), ('top_dishes', 'JSON'))


def _missing_columns(conn):
    have = {c['name'] for c in inspect(conn).get_columns('places')}
    return [(name, kind) for name, kind in NEW_COLUMNS if name not in have]


def _migrate_columns():
    """Add the 2026-12-25 columns to an older table. Only adds; safe to re-run."""
    with engine.connect() as conn:
        if not _missing_columns(conn):
            return   # The usual start: no write lock needed.
    with engine.connect() as conn:
        # Several workers start at once: take the write lock, then look again.
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')
        for name, kind in _missing_columns(conn):
            conn.exec_driver_sql(f'ALTER TABLE places ADD COLUMN {name} {kind}')
        conn.commit()


class PlaceError(Exception):
    def __init__(self, code, message, status=400, params=None):
        super().__init__(message)
        self.code, self.status, self.params = code, status, params


def overall_score(place):
    """The unrounded total, or None. Restaurants: weighted mean of the filled
    parts, falling back to the single rating given before parts existed.
    Trails and guides: their single rating."""
    if place.category == 'restaurant':
        parts = [(weight, getattr(place, key)) for key, weight in RATING_WEIGHTS.items()
                 if getattr(place, key) is not None]
        if parts:
            return sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    return place.rating


def _serialize(row):
    result = {c.name: getattr(row, c.name) for c in Place.__table__.columns if c.name not in HIDDEN}
    result['top_dishes'] = row.top_dishes or []
    result['score'] = overall_score(row)
    for key in ('created_at', 'updated_at'):
        # Always six decimals, so the client can order these as text.
        result[key] = result[key].isoformat(timespec='microseconds') + 'Z'
    return result


HIDDEN = {'cover_key', 'link_url', 'price_level', 'sort_order'}
TEXT_LIMITS = {'title': 80, 'subtitle': 80, 'summary': 200, 'body': None, 'address': 200}
# (minimum, maximum, step); step None means any fraction.
NUMBER_RULES = {'price_per_person': (1, 9999, 1), 'rating': (0, 5, 0.5),
                **{key: (0, 5, 0.5) for key in RATING_WEIGHTS},
                'distance_km': (0, None, None), 'duration_min': (0, 2147483647, 1)}
MAX_DISHES, DISH_LIMIT = 3, 60
RESTAURANT_ONLY = {'price_per_person', 'top_dishes', *RATING_WEIGHTS}
EDITABLE = set(TEXT_LIMITS) | set(NUMBER_RULES) | {'category', 'cuisine', 'difficulty', 'top_dishes', 'published'}


def _clean_dishes(value):
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(dish, str) for dish in value):
        raise PlaceError('BAD_PLACE', 'Top dishes must be a list of names.')
    dishes = [dish.strip() for dish in value if dish.strip()]
    if len(dishes) > MAX_DISHES or any(len(dish) > DISH_LIMIT for dish in dishes):
        raise PlaceError('BAD_PLACE', f'At most {MAX_DISHES} dishes of {DISH_LIMIT} characters each.')
    return dishes or None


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
    for key, (minimum, maximum, step) in NUMBER_RULES.items():
        value = data.get(key)
        if value is None:
            data[key] = None
            continue
        try:
            finite = isinstance(value, (int, float)) and math.isfinite(value)
        except OverflowError:
            finite = False
        if (isinstance(value, bool) or not finite or value < minimum
                or (maximum is not None and value > maximum)
                or (step is not None and value / step != int(value / step))):
            raise PlaceError('BAD_PLACE', 'Check the numeric fields and their ranges.')
        data[key] = int(value) if step == 1 else value
    data['top_dishes'] = _clean_dishes(data.get('top_dishes'))
    if data['category'] != 'restaurant' and any(data.get(key) is not None for key in RESTAURANT_ONLY):
        raise PlaceError('BAD_PLACE', 'Price per person, the three ratings and top dishes are for restaurants only.')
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
        # Best total first, unrated last, newer first on a tie. The total is
        # computed, so this sorts here; placeGroups.js applies the same rule.
        places = [_serialize(row) for row in query.order_by(Place.created_at.desc()).all()]
        return sorted(places, key=lambda p: (p['score'] is None, -(p['score'] or 0)))


def get_place(place_id, is_horizon=False):
    with Session() as s:
        row = _require(s, place_id)
        if not row.published and not is_horizon:
            raise PlaceError('PLACE_NOT_FOUND', 'Place not found.', 404)
        return _serialize(row)


def create_place(payload, created_by):
    data = dict(payload)
    if data.get('category') == 'restaurant':
        data['rating'] = None   # A restaurant's total comes only from its parts.
    data = _validate(data)
    with Session() as s:
        row = Place(**data, created_by=created_by)
        s.add(row)
        s.commit()
        return _serialize(row)


def _name_key(name):
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


MAX_IMPORT = 200
_CUISINE_BY_NAME = {_name_key(name): c['slug'] for c in CUISINES for name in c.values()}


def import_places(text, created_by, save=False):
    """Restaurants from pasted text, one `name | cuisine | address` per line.

    Returns one result per line: `new`, `skipped` (that name is already listed,
    or earlier in the text) or `error`. Only with `save` are the new ones
    created, all in one transaction; the rest never block them."""
    lines = [(n, line.strip()) for n, line in enumerate(text.split('\n'), 1) if line.strip()] if isinstance(text, str) else []
    if not 0 < len(lines) <= MAX_IMPORT:
        raise PlaceError('BAD_IMPORT', f'Send 1 to {MAX_IMPORT} lines of text.', params={'max': MAX_IMPORT})
    results = []
    with Session() as s:
        if save:
            s.execute(sql_text('BEGIN IMMEDIATE'))   # Two saves at once must not both miss a name.
        seen = {_name_key(title) for title, in s.query(Place.title)}
        for number, line in lines:
            parts = [part.strip() for part in line.replace('｜', '|').split('|')]
            result = {'line': number, 'text': line}
            results.append(result)
            if len(parts) not in (2, 3):
                result.update(status='error', code='BAD_LINE')
                continue
            try:
                data = _validate({'category': 'restaurant', 'title': parts[0],
                                  'cuisine': _CUISINE_BY_NAME.get(_name_key(parts[1])), 'address': ''.join(parts[2:])})
            except PlaceError as error:
                result.update(status='error', code=error.code)
                continue
            key = _name_key(data['title'])
            result.update({k: data[k] for k in ('title', 'cuisine', 'address')}, status='skipped' if key in seen else 'new')
            if key not in seen:
                seen.add(key)
                if save:
                    s.add(Place(**data, created_by=created_by))
        if save:
            s.commit()
    return results


def update_place(place_id, payload):
    with Session() as s:
        row = _require(s, place_id)
        merged = {**{key: getattr(row, key) for key in EDITABLE},
                  **{key: value for key, value in payload.items() if key in EDITABLE}}
        if merged['category'] != 'restaurant':
            # Moving out of restaurants drops what only restaurants have.
            merged.update({key: None for key in RESTAURANT_ONLY if key not in payload})
        if merged['category'] == 'restaurant':
            # Not editable: a rating from before the parts stays as it was, and
            # a trail's own rating does not become a restaurant total.
            merged['rating'] = row.rating if row.category == 'restaurant' else None
        data = _validate(merged)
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
