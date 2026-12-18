"""Moderation schema. Routes, visibility rules, and write helpers land separately."""

import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime, Index, Integer, String, UniqueConstraint, text
from sqlalchemy.orm import declarative_base

from Backend.Controller.market_db import engine, Session

Base = declarative_base()

REPORT_TARGET_TYPES = (
    'listing', 'wanted', 'sublet', 'task', 'message', 'wall_post',
    'private_message', 'group_message', 'review', 'user',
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
