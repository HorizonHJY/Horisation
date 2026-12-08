"""Public version-history API.

Both endpoints are read-only and unauthenticated: a version banner has no
business leaking anything that isn't already on the Help page. Nothing here
reaches secrets, usernames or deploy run ids — only the version string,
short git sha, released_at and the bilingual one-liner."""
from flask import Blueprint, jsonify, request

from Backend.Controller.release_db import get_current, get_history


release_bp = Blueprint('release', __name__, url_prefix='/api/version')


@release_bp.route('', methods=['GET'])
def api_version_current():
    row = get_current()
    if not row:
        return jsonify({'ok': True, 'release': None})
    return jsonify({'ok': True, 'release': row})


@release_bp.route('/history', methods=['GET'])
def api_version_history():
    try:
        limit = int(request.args.get('limit', 50))
    except (TypeError, ValueError):
        limit = 50
    return jsonify({'ok': True, 'releases': get_history(limit)})
