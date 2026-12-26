"""
travel_guide_db.py
Public travel guides: a copy of one trip's itinerary, taken when its owner
publishes it, that anybody can browse and members can copy from.

A guide is separate from sharing the trip itself. The plan ID lets a friend
join and edit the trip; a guide only lends its content. It is a snapshot, so
later edits stay private until the owner updates the guide.

What a reader gets is the field lists below and nothing else. The snapshot is
built from the same list, so what is not public is not stored here either.
"""

import json
import secrets
import uuid
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Index, Integer, String, Text, text
from sqlalchemy.schema import CreateIndex, CreateTable

from Backend.Controller import travel_db
from Backend.Controller.travel_db import MAX_DAYS, TravelEntry, TravelPlan, TravelPlanMember

CITY_MAX = 60
INTRO_MAX = 200
PAGE_SIZE = 24
# Where people here travel: the US, then Asia, then Europe. ISO codes; names are
# the browser's business (lib/countries.js). A guide under a code that is no
# longer listed stays readable and its owner can still update it.
COUNTRIES = (
    'US '
    'AE CN HK ID IN JP KH KR LA LK MO MV MY NP PH SG TH TR TW VN '
    'AT BE BG CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IS IT LT LU LV MC MT NL NO PL PT RO SE SI SK VA').split()
# In the US the second level is the state. Same list as lib/countries.js.
US_STATES = (
    'Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 'Delaware',
    'District of Columbia', 'Florida', 'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa', 'Kansas',
    'Kentucky', 'Louisiana', 'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota', 'Mississippi',
    'Missouri', 'Montana', 'Nebraska', 'Nevada', 'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
    'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon', 'Pennsylvania', 'Rhode Island',
    'South Carolina', 'South Dakota', 'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington',
    'West Virginia', 'Wisconsin', 'Wyoming',
)
_COPIED = ('type', 'time_start', 'time_end', 'name', 'address', 'notes')


class TravelGuide(travel_db.Base):
    __tablename__ = 'travel_guides'
    # Random and unrelated to the plan ID, which edits and must not leak.
    id         = Column(String(16), primary_key=True)
    plan_id    = Column(String(10), nullable=False, unique=True)
    author     = Column(String(64), nullable=False)
    title      = Column(Text, nullable=False)
    country    = Column(String(2), nullable=False)   # one of COUNTRIES
    city       = Column(String(CITY_MAX), nullable=False)   # in the US, one of US_STATES
    city_key   = Column(String(CITY_MAX * 3), nullable=False)   # casefolded; SQLite's lower() knows A-Z only
    intro      = Column(String(INTRO_MAX), nullable=False, default='')
    cover_key  = Column(Text)
    cover_url  = Column(Text)
    num_days   = Column(Integer, nullable=False)
    entries    = Column(Text, nullable=False)      # JSON, in reading order
    show_notes = Column(Boolean, nullable=False, default=False)
    taken_down = Column(Boolean, nullable=False, default=False)   # by an admin
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    __table_args__ = (Index('ix_travel_guides_updated', 'updated_at'),)


class GuideError(Exception):
    """`code` is what the client translates."""
    def __init__(self, code, **params):
        super().__init__(code)
        self.code, self.params = code, params


def init_guides():
    """Several workers boot at once, so every statement tolerates the others."""
    table = TravelGuide.__table__
    with travel_db.engine.begin() as conn:
        conn.execute(CreateTable(table, if_not_exists=True))
        for index in table.indexes:
            conn.execute(CreateIndex(index, if_not_exists=True))


# ── Reading ───────────────────────────────────────────────────────────────────

def _shared_by(s, username):
    """The author's display name, or None. Never the username: signing up
    without a display name stores the username in its place, so an equal value
    counts as not set."""
    name = (s.execute(text('select display_name from user where username = :u'),
                      {'u': username}).scalar() or '').strip()
    return name if name and name.casefold() != username.casefold() else None


def _card(s, g, viewer, is_admin):
    out = {
        'id': g.id, 'title': g.title, 'country': g.country, 'city': g.city, 'intro': g.intro, 'cover_url': g.cover_url,
        'num_days': g.num_days, 'shared_by': _shared_by(s, g.author),
        'updated_at': g.updated_at.isoformat(), 'mine': viewer is not None and g.author == viewer,
    }
    if is_admin:
        out['taken_down'] = bool(g.taken_down)
    return out


def _listed(s, is_admin):
    q = s.query(TravelGuide)
    return q if is_admin else q.filter(TravelGuide.taken_down.is_(False))


def list_places(is_admin=False):
    """[{'country', 'cities'}]: only where there is a guide to read. Spellings
    that differ by case are one city, shown as last published."""
    with travel_db.Session() as s:
        rows = (_listed(s, is_admin).with_entities(TravelGuide.country, TravelGuide.city_key, TravelGuide.city)
                .order_by(TravelGuide.updated_at).all())
    places = {}
    for country, key, city in rows:
        places.setdefault(country, {})[key] = city
    return [{'country': c, 'cities': [places[c][k] for k in sorted(places[c])]} for c in sorted(places)]


def list_guides(country='', cities=(), offset=0, viewer=None, is_admin=False):
    """(cards, has_more), newest first. An admin also sees what was taken
    down, or there would be no way back to it. `cities` are spellings of the
    same place: a region from the list and what somebody typed for it."""
    keys = {c.casefold() for c in cities if c}
    with travel_db.Session() as s:
        q = _listed(s, is_admin)
        if country:
            q = q.filter(TravelGuide.country == country)
        if keys:
            q = q.filter(TravelGuide.city_key.in_(keys))
        rows = q.order_by(TravelGuide.updated_at.desc(), TravelGuide.id).offset(offset).limit(PAGE_SIZE + 1).all()
        return [_card(s, g, viewer, is_admin) for g in rows[:PAGE_SIZE]], len(rows) > PAGE_SIZE


def _visible(s, guide_id, is_admin=False):
    g = s.get(TravelGuide, guide_id)
    if not g or (g.taken_down and not is_admin):
        raise GuideError('GUIDE_NOT_FOUND')
    return g


def get_guide(guide_id, viewer=None, is_admin=False):
    with travel_db.Session() as s:
        g = _visible(s, guide_id, is_admin)
        return {**_card(s, g, viewer, is_admin), 'entries': json.loads(g.entries)}


# ── The owner's side ──────────────────────────────────────────────────────────

def _snapshot(s, plan, show_notes):
    """The plan's entries as the planner shows them: dragged position, then
    time, untimed last. A removed day can leave rows behind; they stay out."""
    rows = (s.query(TravelEntry)
             .filter(TravelEntry.plan_id == plan.id, TravelEntry.day_number.between(1, plan.num_days)).all())
    rows.sort(key=lambda e: (e.day_number, e.display_order or 0, e.time_start is None, e.time_start or ''))
    fields = ('day_number', 'type', 'time_start', 'time_end', 'name', 'address') + (('notes',) if show_notes else ())
    return [{'id': i, **{f: getattr(e, f) for f in fields}} for i, e in enumerate(rows, 1)]


def _owned_plan(s, plan_id, username):
    plan = s.get(TravelPlan, plan_id.upper())
    if not plan:
        raise GuideError('PLAN_NOT_FOUND')
    if plan.created_by != username:
        raise GuideError('NOT_PLAN_OWNER')
    return plan


def _guide_of(s, plan_id):
    return s.query(TravelGuide).filter_by(plan_id=plan_id.upper()).first()


def is_public(plan_id):
    with travel_db.Session() as s:
        g = _guide_of(s, plan_id)
        return bool(g and not g.taken_down)


def owner_view(plan_id, username):
    """What the publish dialog needs; None when the plan has no guide."""
    with travel_db.Session() as s:
        plan = _owned_plan(s, plan_id, username)
        g = _guide_of(s, plan.id)
        if not g:
            return None
        return {
            'id': g.id, 'country': g.country, 'city': g.city, 'intro': g.intro, 'cover_url': g.cover_url,
            'show_notes': bool(g.show_notes), 'taken_down': bool(g.taken_down),
            'updated_at': g.updated_at.isoformat(),
            # Has the trip changed since the guide was last updated?
            'outdated': (plan.name, plan.num_days, _snapshot(s, plan, g.show_notes))
                        != (g.title, g.num_days, json.loads(g.entries))
                        or bool(plan.country and plan.city and (plan.country, plan.city) != (g.country, g.city)),
        }


def check_place(country, city, *kept):
    """A trip may leave both or only the city empty. `kept` are the (country,
    city) pairs already stored, which are always accepted again."""
    if country not in COUNTRIES and (country or city) and country not in [c for c, _ in kept if c]:
        raise GuideError('GUIDE_COUNTRY_REQUIRED')
    if country == 'US' and city and city not in US_STATES and (country, city) not in kept:
        raise GuideError('GUIDE_STATE_REQUIRED')
    if len(city) > CITY_MAX:
        raise GuideError('GUIDE_TEXT_TOO_LONG')


def check_publish(plan_id, username, country, city, intro):
    """Everything that can refuse a publish, before a cover is uploaded."""
    if not country:
        raise GuideError('GUIDE_COUNTRY_REQUIRED')
    if not city and country == 'US':
        raise GuideError('GUIDE_STATE_REQUIRED')
    if not city:
        raise GuideError('GUIDE_CITY_REQUIRED')
    if len(intro) > INTRO_MAX:
        raise GuideError('GUIDE_TEXT_TOO_LONG')
    with travel_db.Session() as s:
        plan = _owned_plan(s, plan_id, username)
        g = _guide_of(s, plan.id)
        check_place(country, city, (plan.country, plan.city), *([(g.country, g.city)] if g else []))
        if g and g.taken_down:
            raise GuideError('GUIDE_TAKEN_DOWN')
        if not _snapshot(s, plan, False):
            raise GuideError('GUIDE_EMPTY')


def publish(plan_id, username, country, city, intro, show_notes, cover=None, remove_cover=False):
    """Publish the plan as it is now, or bring its guide up to date. `cover` is
    a new (key, url). Returns the R2 key of a cover no longer in use, or None."""
    with travel_db.Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        plan = _owned_plan(s, plan_id, username)
        g = _guide_of(s, plan.id)
        if g and g.taken_down:
            raise GuideError('GUIDE_TAKEN_DOWN')
        entries = _snapshot(s, plan, show_notes)
        if not g:
            g = TravelGuide(id=secrets.token_hex(8), plan_id=plan.id, author=username)
            s.add(g)
        old = None
        if cover or remove_cover:
            old = g.cover_key
            g.cover_key, g.cover_url = cover or (None, None)
        g.title, g.num_days = plan.name, plan.num_days
        g.country = plan.country = country   # one place for the trip and its guide
        plan.city = city
        g.city, g.city_key, g.intro, g.show_notes = city, city.casefold(), intro, show_notes
        g.entries = json.dumps(entries, ensure_ascii=False)
        g.updated_at = datetime.utcnow()
        s.commit()
        return old


def unpublish(plan_id, username):
    """Take the guide off the site. Returns its cover key. A guide an admin
    took down stays as it is, or this would be the way around that."""
    with travel_db.Session() as s:
        g = _guide_of(s, _owned_plan(s, plan_id, username).id)
        if not g:
            return None
        if g.taken_down:
            raise GuideError('GUIDE_TAKEN_DOWN')
        key = g.cover_key
        s.delete(g)
        s.commit()
        return key


def forget_plan(plan_id):
    """The plan was deleted; its guide goes with it. Returns the cover key."""
    with travel_db.Session() as s:
        g = _guide_of(s, plan_id)
        if not g:
            return None
        key = g.cover_key
        s.delete(g)
        s.commit()
        return key


def set_taken_down(guide_id, taken_down):
    with travel_db.Session() as s:
        _visible(s, guide_id, is_admin=True).taken_down = taken_down
        s.commit()


# ── Copying ───────────────────────────────────────────────────────────────────

def _display_orders(entries):
    """The planner sorts by dragged position, then time; an undragged day is all
    zeros. So a day already in time order gets zeros, any other its positions."""
    days = {}
    for e in entries:
        days.setdefault(e['day_number'], []).append((e['time_start'] is None, e['time_start'] or ''))
    by_time = {d for d, times in days.items() if times == sorted(times)}
    return [0 if e['day_number'] in by_time else i for i, e in enumerate(entries)]


def copy_from(guide_id, username, plan_id=None, name='', day=None, entry_id=None, to_day=None):
    """Copy a guide, one `day` of it or one entry, into a plan.

    Without `plan_id` the copy becomes a new plan. Into a plan of the caller's,
    days are always added after the last one and what is there is not touched;
    a single entry goes on `to_day`, an existing day. All or nothing.
    Returns {'id', 'name', 'num_days', 'day'}: the plan and where the copy starts.
    """
    from Backend.Controller import bill_db
    with travel_db.Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        g = _visible(s, guide_id)
        entries, days = json.loads(g.entries), g.num_days
        if entry_id is not None:
            entries = [{**e, 'day_number': 1} for e in entries if e['id'] == entry_id]
            days = 1
            if not entries:
                raise GuideError('ENTRY_NOT_FOUND')
        elif day is not None:
            if not 1 <= day <= g.num_days:
                raise GuideError('BAD_DAY')
            entries = [{**e, 'day_number': 1} for e in entries if e['day_number'] == day]
            days = 1

        if plan_id is None:
            if days > MAX_DAYS:   # a trip from before the limit
                raise GuideError('PLAN_FULL', max=MAX_DAYS)
            pid = travel_db.new_plan_id(s)
            plan = TravelPlan(id=pid, name=name.strip() or g.title, created_by=username, num_days=days, bill_id=pid,
                              country=g.country, city=g.city)
            s.add(plan)
            first = 1
        else:
            plan = s.get(TravelPlan, plan_id.upper())
            if not plan or (plan.created_by != username and not s.query(TravelPlanMember.id)
                            .filter_by(plan_id=plan.id, username=username).first()):
                raise GuideError('PLAN_NOT_FOUND')
            if entry_id is not None:
                if to_day is None or not 1 <= to_day <= plan.num_days:
                    raise GuideError('BAD_DAY')
                first = to_day
            else:
                first = plan.num_days + 1
                if plan.num_days + days > MAX_DAYS:
                    raise GuideError('PLAN_FULL', max=MAX_DAYS)
                plan.num_days += days

        orders = _display_orders(entries)
        if to_day is not None and entry_id is not None and plan_id is not None:
            # Last on a day that has been dragged; by time on one that has not.
            top = max((o or 0 for (o,) in s.query(TravelEntry.display_order)
                       .filter_by(plan_id=plan.id, day_number=first)), default=0)
            orders = [top + 1 if top else 0]
        for e, order in zip(entries, orders):
            s.add(TravelEntry(id=str(uuid.uuid4()), plan_id=plan.id, day_number=first + e['day_number'] - 1,
                              display_order=order, **{f: e.get(f) for f in _COPIED}))
        out = {'id': plan.id, 'name': plan.name, 'num_days': plan.num_days, 'day': first}
        s.commit()
    if plan_id is None:
        bill_db.create_bill_for_plan(out['id'], out['name'], username)
    return out
