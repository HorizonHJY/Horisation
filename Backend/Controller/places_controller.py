"""Member-readable, Horizon-curated Places, one R2 cover per entry, and
members' scored comments."""
from flask import Blueprint, current_app, jsonify, request

from .auth_controller import horizon_required, login_required
from . import places_db as db, r2_manager

places_bp = Blueprint('places', __name__, url_prefix='/api/places')


@places_bp.errorhandler(db.PlaceError)
def _place_error(error):
    params = {'params': error.params} if error.params else {}
    return jsonify(ok=False, code=error.code, error=str(error), **params), error.status


def _body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise db.PlaceError('INVALID_JSON', 'JSON object required.')
    return data


def _is_horizon():
    return request.current_user.get('role') == 'horizon'


def _delete_cover_object(key):
    if key:
        try:
            if not r2_manager.delete_image(key):
                current_app.logger.warning('Place cover cleanup failed')
        except Exception:
            current_app.logger.warning('Place cover cleanup failed', exc_info=True)


@places_bp.route('', methods=['GET'], strict_slashes=False)
@login_required
def index():
    return jsonify(ok=True, categories=db.PLACE_CATEGORIES, cuisines=db.CUISINES,
                   rating_weights=db.RATING_WEIGHTS, places=db.list_places(_is_horizon()))


@places_bp.route('/categories', methods=['GET'])
@login_required
def categories():
    return jsonify(ok=True, categories=db.PLACE_CATEGORIES, cuisines=db.CUISINES,
                   rating_weights=db.RATING_WEIGHTS)


def _detail(place_id):
    return jsonify(ok=True, place=db.get_place(place_id, _is_horizon()),
                   comments=db.list_comments(place_id, request.current_user['username']))


@places_bp.route('/<place_id>', methods=['GET'])
@login_required
def detail(place_id):
    return _detail(place_id)


@places_bp.route('/<place_id>/comment', methods=['PUT'])
@login_required
def save_comment(place_id):
    db.save_comment(place_id, request.current_user['username'], _body(), _is_horizon())
    return _detail(place_id)


@places_bp.route('/comments/<comment_id>', methods=['DELETE'])
@login_required
def delete_comment(comment_id):
    """Your own; Horizon can remove anyone's."""
    return _detail(db.delete_comment(comment_id, None if _is_horizon() else request.current_user['username']))


@places_bp.route('/comments/<comment_id>/vote', methods=['PUT'])
@login_required
def vote_comment(comment_id):
    return jsonify(ok=True, comment=db.vote_comment(
        comment_id, request.current_user['username'], _body().get('value'), _is_horizon()))


@places_bp.route('/comments/<comment_id>/votes', methods=['GET'])
@horizon_required
def comment_votes(comment_id):
    return jsonify(ok=True, votes=db.list_votes(comment_id))


@places_bp.route('', methods=['POST'], strict_slashes=False)
@horizon_required
def create():
    return jsonify(ok=True, place=db.create_place(_body(), request.current_user['username'])), 201


@places_bp.route('/import', methods=['POST'])
@horizon_required
def import_text():
    """Preview by default; `save: true` creates the new ones."""
    body = _body()
    return jsonify(ok=True, results=db.import_places(
        body.get('text'), request.current_user['username'], save=body.get('save') is True))


@places_bp.route('/<place_id>', methods=['PUT'])
@horizon_required
def update(place_id):
    return jsonify(ok=True, place=db.update_place(place_id, _body()))


@places_bp.route('/<place_id>', methods=['DELETE'])
@horizon_required
def delete(place_id):
    old_key = db.delete_place(place_id)
    _delete_cover_object(old_key)
    return jsonify(ok=True)


@places_bp.route('/<place_id>/cover', methods=['POST', 'DELETE'])
@horizon_required
def cover(place_id):
    db.get_place(place_id, is_horizon=True)
    if request.method == 'DELETE':
        old_key = db.set_place_cover(place_id, None, None)
    else:
        file = request.files.get('cover')
        if not file or not file.filename:
            raise db.PlaceError('IMAGE_REQUIRED', 'Choose a cover image.')
        error = r2_manager.validate_image(file)
        if error:
            code, message, params = r2_manager.check_image(file)
            return jsonify(ok=False, code=code, error=message, params=params), 400
        try:
            key, url = r2_manager.upload_image(file.stream, file.filename, prefix='places')
        except Exception:
            current_app.logger.exception('Place cover upload failed')
            return jsonify(ok=False, code='COVER_UPLOAD_FAILED', error='Cover upload failed.'), 502
        try:
            old_key = db.set_place_cover(place_id, key, url)
        except Exception:
            _delete_cover_object(key)
            raise
    _delete_cover_object(old_key)
    return jsonify(ok=True, place=db.get_place(place_id, is_horizon=True))
