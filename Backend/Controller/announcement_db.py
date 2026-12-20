"""Plain-text site notices. Visibility is computed, never persisted on reads."""
import math
import os
import uuid
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

from sqlalchemy import Column, DateTime, Index, String, Text, create_engine, event, or_
from sqlalchemy.orm import declarative_base, sessionmaker


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, '_data', 'market.db')
engine = create_engine(f'sqlite:///{DB_PATH}', connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()


class Announcement(Base):
    __tablename__ = 'announcements'
    __table_args__ = (Index('ix_announcements_status_starts', 'status', 'starts_at'),)

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title_zh = Column(String(120), nullable=False, default='', server_default='')
    title_en = Column(String(120), nullable=False, default='', server_default='')
    body_zh = Column(Text, nullable=False, default='', server_default='')
    body_en = Column(Text, nullable=False, default='', server_default='')
    tone = Column(String(16), nullable=False, default='info', server_default='info')
    link = Column(String(200), nullable=True)
    status = Column(String(16), nullable=False, default='active', server_default='active')
    starts_at = Column(DateTime, nullable=False, default=_utcnow)
    ends_at = Column(DateTime, nullable=True)
    created_by = Column(String(64), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    updated_at = Column(DateTime, nullable=False, default=_utcnow)


def init_announcement_db():
    Base.metadata.create_all(engine)


class AnnouncementError(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def _iso(value):
    return value.isoformat() + 'Z' if value else None


def _visible(row, now):
    return row.status == 'active' and row.starts_at <= now and (row.ends_at is None or row.ends_at > now)


def _serialize(row, now, mark=None, admin=False):
    result = {key: getattr(row, key) for key in
              ('id', 'title_zh', 'title_en', 'body_zh', 'body_en', 'tone', 'link')}
    result.update(created_at=_iso(row.created_at), ends_at=_iso(row.ends_at),
                  unread=bool(mark and _visible(row, now) and row.created_at > mark))
    if admin:
        result.update(status=row.status, starts_at=_iso(row.starts_at),
                      updated_at=_iso(row.updated_at), visible=_visible(row, now))
    return result


def _clean(data, row=None):
    if not isinstance(data, dict):
        raise AnnouncementError('TITLE_REQUIRED', 'A title is required.')
    fields = {}
    for kind, limit in (('title', 120), ('body', 1000)):
        for lang in ('zh', 'en'):
            key = f'{kind}_{lang}'
            value = data.get(key, getattr(row, key, '') if row else '')
            if not isinstance(value, str):
                raise AnnouncementError(f'{kind.upper()}_REQUIRED', f'{kind.title()} must be text.')
            if len(value) > limit:
                raise AnnouncementError(f'{kind.upper()}_TOO_LONG', f'{kind.title()} must be at most {limit} characters.')
            fields[key] = value.strip()
        if not any(fields[f'{kind}_{lang}'] for lang in ('zh', 'en')):
            raise AnnouncementError(f'{kind.upper()}_REQUIRED', f'A {kind} is required.')
    tone = data.get('tone', row.tone if row else 'info')
    if tone not in ('info', 'warning'):
        raise AnnouncementError('TONE_INVALID', 'Tone must be info or warning.')
    fields['tone'] = tone
    link = data.get('link', row.link if row else None)
    if link not in (None, ''):
        if not isinstance(link, str) or len(link) > 200:
            raise AnnouncementError('LINK_INVALID', 'Link must be a same-origin path of at most 200 characters.')
        # Browsers normalize backslashes and controls before resolving a URL.
        for candidate in (link, unquote(link)):
            if (not candidate.startswith('/') or candidate.startswith('//') or
                    '\\' in candidate or any(ord(c) <= 32 or ord(c) == 127 for c in candidate)):
                raise AnnouncementError('LINK_INVALID', 'Link must be a same-origin path.')
    fields['link'] = link or None
    starts_at = row.starts_at if row else _utcnow()
    if 'starts_at' in data:
        try:
            starts_at = datetime.fromisoformat(data['starts_at'].replace('Z', '+00:00'))
            if starts_at.tzinfo:
                starts_at = starts_at.astimezone(timezone.utc).replace(tzinfo=None)
        except (ValueError, TypeError, AttributeError, OverflowError):
            raise AnnouncementError('DURATION_INVALID', 'Start time must be an ISO date-time.')
    fields['starts_at'] = starts_at
    if 'duration_hours' in data or row is None:
        hours = data.get('duration_hours')
        if hours is None or hours == '':
            fields['ends_at'] = None
        else:
            if (isinstance(hours, bool) or not isinstance(hours, (int, float)) or
                    not math.isfinite(hours) or not 1 <= hours <= 720 or hours != int(hours)):
                raise AnnouncementError('DURATION_INVALID', 'Duration must be a whole number from 1 to 720 hours.')
            try:
                fields['ends_at'] = starts_at + timedelta(hours=int(hours))
            except OverflowError:
                raise AnnouncementError('DURATION_INVALID', 'End time must be a valid date-time.')
    ends_at = fields.get('ends_at', row.ends_at if row else None)
    if ends_at is not None and ends_at <= starts_at:
        raise AnnouncementError('DURATION_INVALID', 'End time must be after the start time.')
    return fields


def list_visible(mark=None):
    now = _utcnow()
    with Session() as s:
        query = s.query(Announcement).filter(
            Announcement.status == 'active', Announcement.starts_at <= now,
            or_(Announcement.ends_at.is_(None), Announcement.ends_at > now))
        count = query.filter(Announcement.created_at > mark).count() if mark else 0
        rows = query.order_by(Announcement.created_at.desc(), Announcement.id.desc()).limit(10).all()
        return [_serialize(row, now, mark) for row in rows], count


def list_all():
    now = _utcnow()
    with Session() as s:
        return [_serialize(row, now, admin=True) for row in s.query(Announcement).order_by(
            Announcement.status.asc(), Announcement.created_at.desc(), Announcement.id.desc()).all()]


def create(data, username):
    fields = _clean(data)
    now = _utcnow()
    with Session() as s:
        row = Announcement(**fields, created_by=username, created_at=now, updated_at=now)
        s.add(row)
        s.commit()
        return _serialize(row, now, admin=True)


def change(announcement_id, data=None, action='edit'):
    with Session() as s:
        row = s.get(Announcement, announcement_id)
        if row is None:
            raise AnnouncementError('ANNOUNCEMENT_NOT_FOUND', 'Announcement not found.', 404)
        now = _utcnow()
        if action == 'delete':
            s.delete(row)
            s.commit()
            return None
        if action == 'archive':
            row.status = 'archived'
        else:
            for key, value in _clean(data, row).items():
                setattr(row, key, value)
        row.updated_at = now
        s.commit()
        return _serialize(row, now, admin=True)
