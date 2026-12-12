"""
activity_controller.py
Admin-only read of who has been around and whether the daily card gets turned.

  GET /api/admin/activity?limit=10&days=7          (admin or horizon role)

    online       people by last authenticated request, newest first
                 [{username, display_name, last_seen_at}], at most `limit`
    today        {day, draws, reveals} for the current business day
    reveal_rate  {days, since, draws, reveals, rate, series:[{day, draws, reveals}]}

This is the only route that ever emits `last_seen_at`. Everything else that
serialises a user goes through market_db._user_to_dict, which does not know
the column. A non-admin gets 403 from admin_required; a guest 401.
"""

from flask import Blueprint, jsonify, request

from Backend.Controller.auth_controller import admin_required
from Backend.Controller import market_db, tarot_db
from Backend.Service.ai import today_key

activity_bp = Blueprint('admin_activity', __name__, url_prefix='/api/admin/activity')

DEFAULT_LIMIT, MAX_LIMIT = 10, 50
DEFAULT_DAYS, MAX_DAYS = 7, 90


def _int_arg(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(request.args.get(name, default))))
    except (TypeError, ValueError):
        return default


@activity_bp.route('', methods=['GET'])
@admin_required
def activity():
    limit = _int_arg('limit', DEFAULT_LIMIT, 1, MAX_LIMIT)
    days = _int_arg('days', DEFAULT_DAYS, 1, MAX_DAYS)
    stats = tarot_db.daily_stats(today_key(), days)
    return jsonify({
        'ok': True,
        'online': market_db.db_recent_online(limit),
        'today': stats['today'],
        'reveal_rate': stats['window'],
    })
