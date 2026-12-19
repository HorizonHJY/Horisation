"""Shared, read-only moderation exclusions; no request state outside the cache."""
from dataclasses import dataclass

from flask import g, has_request_context

from Backend.Controller import moderation_db


@dataclass(frozen=True)
class Exclusion:
    users: frozenset
    hidden: dict

    def allows(self, target_type, target_id, owner):
        return (owner not in self.users and owner not in self.hidden.get('user', set())
                and str(target_id) not in self.hidden.get(target_type, set()))

    def query(self, query, target_type, id_column, owner_column):
        users = self.users | self.hidden.get('user', set())
        if users:
            query = query.filter(~owner_column.in_(users))
        ids = self.hidden.get(target_type, set())
        if ids:
            query = query.filter(~id_column.in_(ids))
        return query


def exclude_for(viewer):
    """Return a consistent per-viewer snapshot, cached for this request only."""
    if has_request_context():
        cache = g.setdefault('_moderation_exclusions', {})
        if viewer in cache:
            return cache[viewer]
    hidden = {kind: set() for kind in moderation_db.REPORT_TARGET_TYPES}
    with moderation_db.Session() as db:
        for kind, target_id in db.query(moderation_db.HiddenContent.target_type,
                                        moderation_db.HiddenContent.target_id):
            hidden.setdefault(kind, set()).add(target_id)
    result = Exclusion(moderation_db.blocked_pairs(viewer) if viewer else frozenset(), hidden)
    if has_request_context():
        cache[viewer] = result
    return result
