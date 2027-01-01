"""/api/cat-puzzle/* : 猫猫归位. Rules, clock and storage are in cat_puzzle_db.

  GET  /level              the level I have reached, or when the next ones open
  POST /level/<n>          {cats}        clear it; the answer is the next one
  GET  /daily              today's puzzle, only once I have opened it
  POST /daily              open today's puzzle; the first time starts the clock
  POST /daily/clear        {day, cats}   the first clear sets the time
  GET  /leaderboard/<by>   daily | levels

`cats` is the column of the cat in each row.
"""

from flask import Blueprint, jsonify, request

from Backend.Controller import cat_puzzle_db as db
from Backend.Controller.auth_controller import login_required

cat_puzzle_bp = Blueprint('cat_puzzle', __name__, url_prefix='/api/cat-puzzle')
_BOARDS = {'daily': db.daily_board, 'levels': db.levels_board}


def _me() -> str:
    return request.current_user['username']


def _body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _wrong():
    return jsonify({'ok': False, 'code': 'CAT_PUZZLE_WRONG', 'error': 'That is not the solution.'}), 400


@cat_puzzle_bp.route('/level', methods=['GET'])
@login_required
def level():
    return jsonify({'ok': True, **db.reached(_me())})


@cat_puzzle_bp.route('/level/<int:n>', methods=['POST'])
@login_required
def clear_level(n):
    if not db.clear_level(_me(), n, _body().get('cats')):
        return _wrong()
    return jsonify({'ok': True, **db.reached(_me())})


@cat_puzzle_bp.route('/daily', methods=['GET', 'POST'])
@login_required
def daily():
    return jsonify({'ok': True, **(db.open_daily if request.method == 'POST' else db.daily)(_me())})


@cat_puzzle_bp.route('/daily/clear', methods=['POST'])
@login_required
def clear_daily():
    data = _body()
    result = db.clear_daily(_me(), data.get('day'), data.get('cats'))
    return jsonify({'ok': True, **result}) if result else _wrong()


@cat_puzzle_bp.route('/leaderboard/<any(daily, levels):by>', methods=['GET'])
@login_required
def leaderboard(by):
    return jsonify({'ok': True, **_BOARDS[by](_me())})
