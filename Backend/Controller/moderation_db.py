"""Moderation schema. Routes, visibility rules, and write helpers land separately."""

import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime, Index, Integer, String, UniqueConstraint, text
from sqlalchemy.orm import declarative_base

from Backend.Controller.market_db import engine, get_friends, Session

Base = declarative_base()

REPORT_TARGET_TYPES = (
    'listing', 'wanted', 'sublet', 'task', 'message', 'wall_post',
    'private_message', 'group_message', 'review', 'place_comment', 'user',
)
REPORT_REASONS = (
    'spam', 'scam', 'harassment', 'sexual', 'violence', 'illegal', 'privacy', 'other',
)
REPORT_STATUSES = ('open', 'resolved', 'dismissed')
REPORT_ACTIONS = ('ignore', 'hide', 'delete', 'suspend')
REPORT_SLA_HOURS = 24


class Report(Base):
    __tablename__ = 'reports'
    __table_args__ = (
        Index('uq_report_open', 'reporter', 'target_type', 'target_id', unique=True,
              sqlite_where=text("status = 'open'"),
              postgresql_where=text("status = 'open'")),
        Index('ix_reports_status_created', 'status', 'created_at'),
    )

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    reporter = Column(String(100), nullable=False)
    target_type = Column(String(20), nullable=False)
    target_id = Column(String(100), nullable=False)
    target_owner = Column(String(100), nullable=False)
    reason = Column(String(20), nullable=False)
    note = Column(String(300), nullable=True)
    status = Column(String(12), nullable=False, default='open', server_default='open')
    action = Column(String(16), nullable=True)
    resolved_by = Column(String(100), nullable=True)
    resolved_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class Block(Base):
    __tablename__ = 'blocks'
    __table_args__ = (
        UniqueConstraint('blocker', 'blocked'),
        Index('ix_blocks_blocked', 'blocked'),
        {'sqlite_autoincrement': True},
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    blocker = Column(String(100), nullable=False)
    blocked = Column(String(100), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class HiddenContent(Base):
    __tablename__ = 'hidden_content'

    target_type = Column(String(20), primary_key=True)
    target_id = Column(String(100), primary_key=True)
    hidden_by = Column(String(100), nullable=False)
    report_id = Column(String(36), nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


def init_moderation_db():
    """Create moderation tables and indexes without changing existing rows."""
    Base.metadata.create_all(engine)


def _report_dict(row):
    fields = ('id', 'reporter', 'target_type', 'target_id', 'target_owner', 'reason',
              'note', 'status', 'action', 'resolved_by', 'resolved_at', 'created_at')
    return {key: (value.isoformat() + 'Z' if isinstance(value, datetime) else value)
            for key in fields for value in [getattr(row, key)]}


def create_report(reporter, target_type, target_id, target_owner, reason, note=None):
    with Session.begin() as db:
        row = Report(reporter=reporter, target_type=target_type, target_id=target_id,
                     target_owner=target_owner, reason=reason, note=note)
        db.add(row)
        db.flush()
        return _report_dict(row)


def list_reports(status='open', limit=100, offset=0):
    with Session() as db:
        query = db.query(Report)
        if status != 'all':
            query = query.filter_by(status=status)
        return [_report_dict(row) for row in query.order_by(Report.created_at.asc())
                .offset(offset).limit(limit).all()]


def resolve_report(report_id, action, by):
    with Session.begin() as db:
        row = db.get(Report, report_id)
        if not row or row.status != 'open':
            return None
        row.status = 'dismissed' if action == 'ignore' else 'resolved'
        row.action, row.resolved_by, row.resolved_at = action, by, datetime.utcnow()
        db.flush()
        return _report_dict(row)


def block(a, b):
    from sqlalchemy.exc import IntegrityError
    try:
        with Session.begin() as db:
            if not db.query(Block).filter_by(blocker=a, blocked=b).first():
                db.add(Block(blocker=a, blocked=b))
    except IntegrityError:
        # A concurrent identical block is already the requested state.
        with Session() as db:
            if not db.query(Block).filter_by(blocker=a, blocked=b).first():
                raise


def unblock(a, b):
    with Session.begin() as db:
        db.query(Block).filter_by(blocker=a, blocked=b).delete()


def list_blocks(a):
    with Session() as db:
        return [{'username': row.blocked, 'created_at': row.created_at.isoformat() + 'Z'}
                for row in db.query(Block).filter_by(blocker=a).order_by(Block.created_at).all()]


def blocked_pairs(username):
    from sqlalchemy import or_
    with Session() as db:
        return frozenset(row.blocked if row.blocker == username else row.blocker
                         for row in db.query(Block).filter(
                             or_(Block.blocker == username, Block.blocked == username)).all())


def visitable_friends(viewer):
    """Whose farm or pet `viewer` may visit: friends, minus blocks either way, minus oneself."""
    return set(get_friends(viewer)) - blocked_pairs(viewer) - {viewer}


def hide(target_type, target_id, by, report_id=None):
    with Session.begin() as db:
        if not db.get(HiddenContent, (target_type, str(target_id))):
            db.add(HiddenContent(target_type=target_type, target_id=str(target_id),
                                 hidden_by=by, report_id=report_id))


def unhide(target_type, target_id):
    with Session.begin() as db:
        db.query(HiddenContent).filter_by(target_type=target_type, target_id=str(target_id)).delete()


def hidden_ids(target_type):
    with Session() as db:
        return {row[0] for row in db.query(HiddenContent.target_id).filter_by(target_type=target_type)}
