"""
pet_controller.py
/api/pet/* — the virtual cat. Thin: validation and the XP hand-off live here,
the meters, the once-a-day constraint and the decay live in pet_db.

  GET   /api/pet/me          my cat + meters + stage + level + what is done today
  POST  /api/pet/adopt       {breed, name}
  PATCH /api/pet/me          {name?, breed?}   change the name, the breed or both
  POST  /api/pet/care        {action: feed|play|brush}
  POST  /api/pet/pet         {username}         a visitor's pat, once a day
  GET   /api/pet/breeds      the ten breeds, for the adoption picker
"""

from functools import wraps

from flask import Blueprint, jsonify, request

from Backend.Controller.auth_controller import login_required
from Backend.Controller import pet_db, xp_db

pet_bp = Blueprint('pet', __name__, url_prefix='/api/pet')

# Closed beta: the pet section is open to horizon only while the mechanic
# is still being validated with the owner. Flip this to False to open it
# to every member; nothing else in this module needs to change.
PET_CLOSED_BETA = True


def _horizon_only(f):
    """403 everyone but horizon while PET_CLOSED_BETA is on.

    Sits inside @login_required, so request.current_user is already set.
    """
    @wraps(f)
    def wrapper(*args, **kwargs):
        if PET_CLOSED_BETA and request.current_user.get('role') != 'horizon':
            return jsonify({'ok': False, 'error': 'Pet is in closed testing.'}), 403
        return f(*args, **kwargs)
    return wrapper


def _me() -> str:
    return request.current_user['username']


@pet_bp.route('/breeds', methods=['GET'])
@login_required
@_horizon_only
def breeds():
    return jsonify({'ok': True, 'breeds': [
        {'slug': slug, 'zh': zh, 'en': en} for slug, (zh, en) in pet_db.BREEDS.items()
    ], 'max_name': pet_db.MAX_NAME_CHARS})


@pet_bp.route('/me', methods=['GET'])
@login_required
@_horizon_only
def me():
    pet = pet_db.get_pet(_me())
    return jsonify({'ok': True, 'pet': pet})


@pet_bp.route('/adopt', methods=['POST'])
@login_required
@_horizon_only
def adopt():
    data = request.get_json(silent=True) or {}
    pet, err = pet_db.adopt(_me(), str(data.get('breed') or ''), data.get('name'))
    if err:
        code = 409 if 'already' in err else 400
        return jsonify({'ok': False, 'error': err}), code
    return jsonify({'ok': True, 'pet': pet}), 201


@pet_bp.route('/me', methods=['PATCH'])
@login_required
@_horizon_only
def update():
    data = request.get_json(silent=True) or {}
    pet, err = pet_db.update(_me(), data.get('name'), data.get('breed'))
    if err:
        return jsonify({'ok': False, 'error': err}), 404 if err == 'No cat yet.' else 400
    return jsonify({'ok': True, 'pet': pet})


@pet_bp.route('/care', methods=['POST'])
@login_required
@_horizon_only
def care():
    data = request.get_json(silent=True) or {}
    action = str(data.get('action') or '')
    username = _me()
    pet, err, applied = pet_db.care(username, action)
    if err:
        return jsonify({'ok': False, 'error': err}), 404 if err == 'No cat yet.' else 400
    xp_added = False
    if applied:
        # ref = day:action, so the same chore on the same day can never pay twice
        # even if the interaction row and the xp row ever disagree.
        xp_added = xp_db.award(username, pet_db.XP_CARE, f"{pet['day']}:{action}", day=pet['day'])
    return jsonify({'ok': True, 'pet': pet, 'applied': applied, 'xp_added': xp_added,
                    'xp_delta': xp_db.RULES[pet_db.XP_CARE][0] if xp_added else 0})


@pet_bp.route('/pet', methods=['POST'])
@login_required
@_horizon_only
def touch():
    data = request.get_json(silent=True) or {}
    owner = str(data.get('username') or '').strip()
    actor = _me()
    if not owner:
        return jsonify({'ok': False, 'error': 'Who?'}), 400
    if owner == actor:
        return jsonify({'ok': False, 'error': 'That is your own cat.'}), 403
    card, err, applied = pet_db.touch(owner, actor)
    if err:
        return jsonify({'ok': False, 'error': err}), 404
    xp_added = False
    if applied:
        day = pet_db.today_key()
        xp_added = xp_db.award(actor, pet_db.XP_TOUCH, f'{day}:{owner}', day=day)
    return jsonify({'ok': True, 'pet': card, 'applied': applied, 'xp_added': xp_added,
                    'xp_delta': xp_db.RULES[pet_db.XP_TOUCH][0] if xp_added else 0})
