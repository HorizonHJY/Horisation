"""Curated places in market.db (English only, written by Horizon) and what
members add to them: one scored comment each, with likes and dislikes."""
import math
import unicodedata
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, Float, Index, Integer, String, Text, func, inspect, text as sql_text
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import declarative_base, sessionmaker

from Backend.Service.visibility import exclude_for
from .market_db import User, engine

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

# A restaurant's total, Horizon's and each member's: change the weights here and nowhere else.
# Relative numbers, not fractions: parts left empty drop out and the rest are
# re-weighted among themselves. The API hands them to the form's live preview.
RATING_WEIGHTS = {'rating_value': 25, 'rating_taste': 50, 'rating_portion': 25}

# Horizon's own score counts as this many members in the overall total.
HOST_WEIGHT = 5
COMMENT_LIMIT = 500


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


class PlaceComment(Base):
    """One per member and place: posting again edits it."""
    __tablename__ = 'place_comments'
    __table_args__ = (Index('ux_place_comments_place_user', 'place_id', 'username', unique=True),)

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    place_id = Column(String(36), nullable=False)
    username = Column(String(100), nullable=False)
    score = Column(Float, nullable=False)
    rating_value = Column(Float)            # restaurants: what `score` was worked out from,
    rating_taste = Column(Float)            # empty on comments from before 2026-12-31
    rating_portion = Column(Float)
    text = Column(String(COMMENT_LIMIT), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_now)
    updated_at = Column(DateTime, nullable=False, default=_now)


class PlaceCommentVote(Base):
    """Who liked (1) or disliked (-1) a comment. Only Horizon may see who."""
    __tablename__ = 'place_comment_votes'

    comment_id = Column(String(36), primary_key=True)
    username = Column(String(100), primary_key=True)
    value = Column(Integer, nullable=False)
    created_at = Column(DateTime, nullable=False, default=_now)


def init_places_db():
    if set(Base.metadata.tables) - set(inspect(engine).get_table_names()):
        with engine.connect() as conn:
            # Several workers start at once: one creates the tables, the rest find them.
            if conn.dialect.name == 'sqlite':
                conn.exec_driver_sql('BEGIN IMMEDIATE')
            Base.metadata.create_all(conn)
            conn.commit()
    _migrate_columns()


NEW_COLUMNS = {
    'places': (('price_per_person', 'INTEGER'), ('rating_value', 'FLOAT'), ('rating_taste', 'FLOAT'),
               ('rating_portion', 'FLOAT'), ('top_dishes', 'JSON')),
    'place_comments': (('rating_value', 'FLOAT'), ('rating_taste', 'FLOAT'), ('rating_portion', 'FLOAT')),
}


def _missing_columns(conn):
    have = {(table, c['name']) for table in NEW_COLUMNS for c in inspect(conn).get_columns(table)}
    return [(table, name, kind) for table, columns in NEW_COLUMNS.items()
            for name, kind in columns if (table, name) not in have]


def _migrate_columns():
    """Add the columns above to older tables. Only adds; safe to re-run."""
    with engine.connect() as conn:
        if not _missing_columns(conn):
            return   # The usual start: no write lock needed.
    with engine.connect() as conn:
        # Several workers start at once: take the write lock, then look again.
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')
        for table, name, kind in _missing_columns(conn):
            conn.exec_driver_sql(f'ALTER TABLE {table} ADD COLUMN {name} {kind}')
        conn.commit()


class PlaceError(Exception):
    def __init__(self, code, message, status=400, params=None):
        super().__init__(message)
        self.code, self.status, self.params = code, status, params


def _weighted(parts):
    """Weighted mean of the filled parts, or None."""
    filled = [(weight, parts[key]) for key, weight in RATING_WEIGHTS.items() if parts[key] is not None]
    return sum(w * v for w, v in filled) / sum(w for w, _ in filled) if filled else None


def host_score(place):
    """Horizon's own unrounded score, or None. Restaurants: weighted mean of the filled
    parts, falling back to the single rating given before parts existed.
    Trails and guides: their single rating."""
    parts = _weighted({key: getattr(place, key) for key in RATING_WEIGHTS}) if place.category == 'restaurant' else None
    return place.rating if parts is None else parts


def _crowd(s, place_id=None):
    """{place id: (comments, scores that count, their sum)}. Hidden comments
    are out; the curator's own comment shows but is already in host_score."""
    counts = PlaceComment.username != Place.created_by
    query = (s.query(PlaceComment.place_id, func.count(), func.count().filter(counts),
                     func.sum(PlaceComment.score).filter(counts))
             .join(Place, Place.id == PlaceComment.place_id).group_by(PlaceComment.place_id))
    if place_id:
        query = query.filter(PlaceComment.place_id == place_id)
    query = exclude_for(None).query(query, 'place_comment', PlaceComment.id, PlaceComment.username)
    return {pid: (total, n, points or 0) for pid, total, n, points in query}


def overall_score(host, n, points):
    """Unrounded total of Horizon's score and `n` members' scores, or None."""
    if not n:
        return host
    if host is None:
        return points / n
    return (HOST_WEIGHT * host + points) / (HOST_WEIGHT + n)


def _iso(value):
    # Always six decimals, so the client can order these as text.
    return value.isoformat(timespec='microseconds') + 'Z'


def _serialize(row, crowd):
    result = {c.name: getattr(row, c.name) for c in Place.__table__.columns if c.name not in HIDDEN}
    result['top_dishes'] = row.top_dishes or []
    comments, n, points = crowd.get(row.id, (0, 0, 0))
    result['host_score'] = host_score(row)
    result['score'] = overall_score(result['host_score'], n, points)
    result['comment_count'] = comments
    for key in ('created_at', 'updated_at'):
        result[key] = _iso(result[key])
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


def _is_number(value, minimum, maximum, step):
    try:
        finite = isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        finite = False
    return (finite and not isinstance(value, bool) and value >= minimum
            and (maximum is None or value <= maximum)
            and (step is None or value / step == int(value / step)))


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
        if not _is_number(value, minimum, maximum, step):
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


def _require_visible(s, place_id, is_horizon):
    row = _require(s, place_id)
    if not row.published and not is_horizon:
        raise PlaceError('PLACE_NOT_FOUND', 'Place not found.', 404)
    return row


def list_places(is_horizon=False):
    with Session() as s:
        query = s.query(Place)
        if not is_horizon:
            query = query.filter(Place.published == 1)
        # Best total first, unrated last, newer first on a tie. The total is
        # computed, so this sorts here; placeGroups.js applies the same rule.
        crowd = _crowd(s)
        places = [_serialize(row, crowd) for row in query.order_by(Place.created_at.desc()).all()]
        return sorted(places, key=lambda p: (p['score'] is None, -(p['score'] or 0)))


def get_place(place_id, is_horizon=False):
    with Session() as s:
        return _serialize(_require_visible(s, place_id, is_horizon), _crowd(s, place_id))


def create_place(payload, created_by):
    data = dict(payload)
    if data.get('category') == 'restaurant':
        data['rating'] = None   # A restaurant's total comes only from its parts.
    data = _validate(data)
    with Session() as s:
        row = Place(**data, created_by=created_by)
        s.add(row)
        s.commit()
        return _serialize(row, {})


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
        return _serialize(row, _crowd(s, place_id))


def delete_place(place_id):
    with Session() as s:
        row = _require(s, place_id)
        old_key = row.cover_key
        _drop_comments(s, PlaceComment.place_id == place_id)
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


# ── Comments ─────────────────────────────────────────────────────────────────

def _drop_comments(s, where):
    ids = s.query(PlaceComment.id).filter(where)
    s.query(PlaceCommentVote).filter(PlaceCommentVote.comment_id.in_(ids)).delete()
    s.query(PlaceComment).filter(where).delete()


def list_comments(place_id, viewer):
    """What `viewer` may see: most liked first, then newest. Votes are counts;
    whose they are never leaves this module except through list_votes."""
    votes = PlaceCommentVote
    tally = [func.count().filter(votes.value == 1), func.count().filter(votes.value == -1),
             func.coalesce(func.max(votes.value).filter(votes.username == viewer), 0)]
    with Session() as s:
        query = (s.query(PlaceComment, User.display_name, User.avatar_url, *tally)
                 .outerjoin(User, User.username == PlaceComment.username)
                 .outerjoin(votes, votes.comment_id == PlaceComment.id)
                 .filter(PlaceComment.place_id == place_id).group_by(PlaceComment.id))
        query = exclude_for(viewer).query(query, 'place_comment', PlaceComment.id, PlaceComment.username)
        return [{'id': c.id, 'username': c.username, 'display_name': name or '', 'avatar_url': avatar,
                 'score': c.score, **{key: getattr(c, key) for key in RATING_WEIGHTS}, 'text': c.text, 'created_at': _iso(c.created_at),
                 'likes': likes, 'dislikes': dislikes, 'my_vote': mine}
                for c, name, avatar, likes, dislikes, mine
                in query.order_by(tally[0].desc(), PlaceComment.created_at.desc())]


def _comment_score(place, own, payload):
    """The score and parts to store, or None. A restaurant takes all three parts and works
    out the score. Editing only the words keeps a score these rules would not take: one from
    before the parts, or a restaurant's on a place that is now a trail or guide."""
    restaurant = place.category == 'restaurant'
    parts = {key: payload.get(key) if restaurant else None for key in RATING_WEIGHTS}
    given = list(parts.values()) if restaurant else [payload.get('score')]
    if all(_is_number(value, 0, 5, 0.5) for value in given):
        return {'score': _weighted(parts) if restaurant else given[0], **parts}
    if own and (given == [own.score] if not restaurant else
                own.rating_taste is None and given == [None] * 3 and 'score' not in payload):
        return {'score': own.score, **parts}


def save_comment(place_id, username, payload, is_horizon=False):
    """Post, or edit, the member's one comment. The score comes with the words."""
    text = payload.get('text')
    text = text.strip() if isinstance(text, str) else ''
    with Session() as s:
        place = _require_visible(s, place_id, is_horizon)
        own = s.query(PlaceComment).filter_by(place_id=place_id, username=username).one_or_none()
        if not exclude_for(username).allows('place_comment', own and own.id, username):
            raise PlaceError('COMMENT_HIDDEN', 'Your comment was hidden, so it cannot be changed.', 403)
        score = _comment_score(place, own, payload)
        if not score or not 0 < len(text) <= COMMENT_LIMIT:
            raise PlaceError('BAD_COMMENT', f'A comment needs a score (restaurants: all three parts) '
                                            f'from 0 to 5 and 1-{COMMENT_LIMIT} characters.')
        values = {**score, 'text': text}
        s.execute(insert(PlaceComment).values(place_id=place_id, username=username, **values)
                  .on_conflict_do_update(index_elements=['place_id', 'username'],
                                         set_={**values, 'updated_at': _now()}))
        s.commit()


def _require_comment(s, comment_id, viewer, is_horizon):
    row = s.get(PlaceComment, comment_id)
    if not row or not exclude_for(viewer).allows('place_comment', row.id, row.username):
        raise PlaceError('COMMENT_NOT_FOUND', 'Comment not found.', 404)
    _require_visible(s, row.place_id, is_horizon)
    return row


def delete_comment(comment_id, username=None):
    """Remove a comment, its score and its votes; `username` limits it to
    their own, while they can see it. Returns the place id."""
    with Session() as s:
        row = _require_comment(s, comment_id, username, False) if username else s.get(PlaceComment, comment_id)
        if not row or username not in (None, row.username):
            raise PlaceError('COMMENT_NOT_FOUND', 'Comment not found.', 404)
        place_id = row.place_id
        _drop_comments(s, PlaceComment.id == comment_id)
        s.commit()
        return place_id


def vote_comment(comment_id, username, value, is_horizon=False):
    """1 likes, -1 dislikes, 0 takes it back. Returns the comment as they see it."""
    if type(value) is not int or value not in (-1, 0, 1):
        raise PlaceError('BAD_VOTE', 'A vote is 1, -1 or 0.')
    with Session() as s:
        row = _require_comment(s, comment_id, username, is_horizon)
        if row.username == username:
            raise PlaceError('OWN_COMMENT', 'You cannot vote on your own comment.')
        if value:
            s.execute(insert(PlaceCommentVote).values(comment_id=comment_id, username=username, value=value)
                      .on_conflict_do_update(index_elements=['comment_id', 'username'],
                                             set_={'value': value, 'created_at': _now()}))
        else:
            s.query(PlaceCommentVote).filter_by(comment_id=comment_id, username=username).delete()
        place_id = row.place_id
        s.commit()
    voted = next((c for c in list_comments(place_id, username) if c['id'] == comment_id), None)
    if not voted:   # deleted in between
        raise PlaceError('COMMENT_NOT_FOUND', 'Comment not found.', 404)
    return voted


def list_votes(comment_id):
    """Who voted, newest first. Horizon only: the controller checks the role."""
    with Session() as s:
        rows = (s.query(PlaceCommentVote, User.display_name, User.avatar_url)
                .outerjoin(User, User.username == PlaceCommentVote.username)
                .filter(PlaceCommentVote.comment_id == comment_id)
                .order_by(PlaceCommentVote.created_at.desc()))
        return [{'username': v.username, 'display_name': name or '', 'avatar_url': avatar, 'value': v.value}
                for v, name, avatar in rows]
