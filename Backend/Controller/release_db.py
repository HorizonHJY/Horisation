"""Version-history store.

One row per production release — version (unique), git_sha, released_at, the
bilingual one-liner shown in the System page, and the deploy run that
recorded it. The deploy script calls `record_release()` after a successful
restart; failed deploys never reach it. Backfill rows (1.0.01 .. 1.0.09) are
seeded from the committed release-history fixture if the table is empty for
that version, so the UI has something to show on first install.
"""
import json
import os
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (Column, DateTime, Integer, String, Text, create_engine,
                        event)
from sqlalchemy.orm import declarative_base, sessionmaker


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH  = os.path.join(BASE_DIR, '_data', 'market.db')

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()


class AppRelease(Base):
    __tablename__ = 'app_releases'

    id            = Column(Integer, primary_key=True, autoincrement=True)
    version       = Column(String(32), unique=True, nullable=False, index=True)
    git_sha       = Column(String(64), nullable=True)
    released_at   = Column(DateTime, nullable=False, default=_utcnow)
    summary_zh    = Column(Text, nullable=False, default='')
    summary_en    = Column(Text, nullable=False, default='')
    deploy_run_id = Column(String(64), nullable=True)
    created_by    = Column(String(64), nullable=True)
    created_at    = Column(DateTime, nullable=False, default=_utcnow)

    def to_dict(self) -> dict:
        return {
            'version': self.version,
            'git_sha': (self.git_sha or '')[:12],
            'released_at': self.released_at.isoformat() + 'Z' if self.released_at else None,
            'summary_zh': self.summary_zh or '',
            'summary_en': self.summary_en or '',
        }


def init_release_db() -> None:
    """Create the table, seed the backfill rows, then make sure the version
    currently declared in release.json exists. The deploy hook normally writes
    it first; this startup pass is the safety net when that hook is skipped."""
    Base.metadata.create_all(engine)
    _seed_backfill()
    _ensure_current_release()


def _ensure_current_release() -> None:
    """Insert/refresh the release.json row on boot.

    A deploy can succeed while `record_release.py` is skipped or fails; without
    this the API would keep showing the previous version. The row is keyed by
    version, so the deploy hook and boot path are idempotent together."""
    path = os.path.join(BASE_DIR, 'release.json')
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return
    version = (data.get('version') or '').strip()
    if not version:
        return
    try:
        released_at = _parse_iso(data.get('released_at'))
    except Exception:
        released_at = None
    try:
        record_release(
            version=version,
            git_sha=data.get('git_sha'),
            summary_zh=data.get('summary_zh') or '',
            summary_en=data.get('summary_en') or '',
            released_at=released_at,
            created_by='startup',
        )
    except Exception as exc:  # never take the app down for version history
        print(f'[release] startup record failed: {exc}', flush=True)


def _seed_backfill() -> None:
    """Insert the committed history fixture for any version not yet in the
    table. Idempotent: existing rows are never touched. Rows written by the
    deploy script win because they are inserted first on every subsequent
    release; the fixture only fills gaps."""
    path = os.path.join(BASE_DIR, 'Backend', 'Controller', 'release_history_seed.json')
    try:
        with open(path, 'r', encoding='utf-8') as f:
            seed = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return
    if not isinstance(seed, list):
        return
    with Session() as s:
        existing = {v for (v,) in s.query(AppRelease.version).all()}
        for row in seed:
            v = (row.get('version') or '').strip()
            if not v or v in existing:
                continue
            try:
                released_at = _parse_iso(row.get('released_at'))
            except Exception:
                released_at = _utcnow()
            s.add(AppRelease(
                version=v,
                git_sha=(row.get('git_sha') or '')[:64] or None,
                released_at=released_at,
                summary_zh=(row.get('summary_zh') or '').strip(),
                summary_en=(row.get('summary_en') or '').strip(),
                deploy_run_id=None,
                created_by='seed',
            ))
        s.commit()


def _parse_iso(s: Optional[str]) -> datetime:
    if not s:
        return _utcnow()
    # Accept trailing Z or offset. Return naive UTC to match other tables.
    s = s.strip()
    if s.endswith('Z'):
        s = s[:-1] + '+00:00'
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def record_release(*, version: str, git_sha: Optional[str],
                   summary_zh: str, summary_en: str,
                   released_at: Optional[datetime] = None,
                   deploy_run_id: Optional[str] = None,
                   created_by: Optional[str] = None) -> dict:
    """Insert a release row. Idempotent on `version`:
    - unknown version → insert;
    - known version with the same git_sha → leave it alone;
    - known version with a different git_sha → update git_sha / summaries /
      deploy_run_id so re-deploys of the same tag keep the latest truth.
    Returns the saved row as a dict with an `inserted` or `updated` flag."""
    version = (version or '').strip()
    if not version:
        raise ValueError('version is required')
    if released_at is None:
        released_at = _utcnow()
    with Session() as s:
        row = s.query(AppRelease).filter(AppRelease.version == version).one_or_none()
        if row is None:
            row = AppRelease(
                version=version,
                git_sha=(git_sha or '')[:64] or None,
                released_at=released_at,
                summary_zh=(summary_zh or '').strip(),
                summary_en=(summary_en or '').strip(),
                deploy_run_id=(deploy_run_id or '')[:64] or None,
                created_by=(created_by or '')[:64] or None,
            )
            s.add(row)
            s.commit()
            out = row.to_dict()
            out['action'] = 'inserted'
            return out
        changed = False
        if git_sha and (row.git_sha or '') != git_sha[:64]:
            row.git_sha = git_sha[:64]; changed = True
        if summary_zh and row.summary_zh != summary_zh.strip():
            row.summary_zh = summary_zh.strip(); changed = True
        if summary_en and row.summary_en != summary_en.strip():
            row.summary_en = summary_en.strip(); changed = True
        if deploy_run_id and (row.deploy_run_id or '') != deploy_run_id[:64]:
            row.deploy_run_id = deploy_run_id[:64]; changed = True
        if changed:
            s.commit()
        out = row.to_dict()
        out['action'] = 'updated' if changed else 'unchanged'
        return out


def get_current() -> Optional[dict]:
    """Newest release by released_at desc, version desc as tie-break."""
    with Session() as s:
        row = (s.query(AppRelease)
                .order_by(AppRelease.released_at.desc(), AppRelease.version.desc())
                .first())
        return row.to_dict() if row else None


def get_history(limit: int = 50) -> list[dict]:
    limit = max(1, min(int(limit or 50), 200))
    with Session() as s:
        rows = (s.query(AppRelease)
                 .order_by(AppRelease.released_at.desc(), AppRelease.version.desc())
                 .limit(limit)
                 .all())
        return [r.to_dict() for r in rows]
