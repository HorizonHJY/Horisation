"""
travel_controller.py
Flask Blueprint for the Travel Planner feature.
Plans are shared by plan ID — anyone signed in with the ID can view and edit
(lightweight collaboration model). Published guides are read-only copies that
need no account to browse; everything else requires login.
"""

from flask import Blueprint, current_app, request, jsonify
from Backend.Controller.auth_controller import admin_required, login_optional, login_required
from Backend.Controller import r2_manager, travel_db, travel_guide_db as guides

travel_bp = Blueprint('travel', __name__, url_prefix='/api/travel')


def _parse_spent_at(value):
    from datetime import date
    if not value:
        return date.today()
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return date.today()


# ── Plans ─────────────────────────────────────────────────────────────────────

@travel_bp.route('/plans', methods=['POST'])
@login_required
def create_plan():
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Plan name is required.'}), 400
    plan = travel_db.create_plan(name, request.current_user['username'])
    return jsonify({'ok': True, 'plan': plan}), 201


@travel_bp.route('/my', methods=['GET'])
@login_required
def my_plans():
    plans = travel_db.get_my_plans(request.current_user['username'])
    return jsonify({'ok': True, 'plans': plans})


@travel_bp.route('/plans/<plan_id>', methods=['GET'])
@login_required
def get_plan(plan_id):
    plan = travel_db.get_plan(plan_id)
    if not plan:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    me = request.current_user['username']
    plan['is_owner'] = plan.get('created_by') == me
    plan['saved']    = travel_db.is_member(plan_id, me)
    plan['is_public'] = guides.is_public(plan_id)
    return jsonify({'ok': True, 'plan': plan})


@travel_bp.route('/plans/<plan_id>/members', methods=['POST'])
@login_required
def add_member(plan_id):
    """Owner adds a real account to a legacy plan whose participants were
    only free-text names."""
    from Backend.Controller import bill_db
    from Backend.Controller.market_db import db_get_user
    plan = travel_db.get_plan(plan_id)
    if not plan:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    me = request.current_user['username']
    if plan.get('created_by') != me:
        return jsonify({'ok': False, 'error': 'Only the owner can add members.'}), 403
    data = request.get_json() or {}
    username = (data.get('username') or '').strip()
    if not username or not db_get_user(username):
        return jsonify({'ok': False, 'error': '账号不存在'}), 400
    travel_db.add_plan_member(plan["id"], username)
    if plan.get('bill_id'):
        bill_db.add_bill_member(plan['bill_id'], username)
    return jsonify({'ok': True, 'plan': travel_db.get_plan(plan_id)})


@travel_bp.route('/plans/<plan_id>/save', methods=['POST'])
@login_required
def save_plan(plan_id):
    """Keep a shared plan in my list without copying it."""
    plan = travel_db.add_plan_member(plan_id, request.current_user['username'])
    if not plan:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    me = request.current_user['username']
    plan['is_owner'] = plan.get('created_by') == me
    plan['saved']    = True
    return jsonify({'ok': True, 'plan': plan})


@travel_bp.route('/plans/<plan_id>', methods=['PUT'])
@login_required
def update_plan(plan_id):
    data     = request.get_json() or {}
    name     = data.get('name', '').strip() or None
    num_days = data.get('num_days')
    if name == '':
        return jsonify({'ok': False, 'error': 'Plan name cannot be empty.'}), 400
    ok = travel_db.update_plan(plan_id, name=name, num_days=num_days)
    if not ok:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    plan = travel_db.get_plan(plan_id)
    return jsonify({'ok': True, 'plan': plan})


@travel_bp.route('/plans/<plan_id>', methods=['DELETE'])
@login_required
def delete_plan(plan_id):
    ok = travel_db.delete_plan(plan_id, request.current_user['username'])
    if not ok:
        return jsonify({'ok': False, 'error': 'Plan not found or permission denied.'}), 404
    _drop_cover(guides.forget_plan(plan_id))
    return jsonify({'ok': True})


# ── Public guides ─────────────────────────────────────────────────────────────

_GUIDE_ERRORS = {
    'INVALID_JSON':        ('Send a JSON object.', 400),
    'BAD_DAY':             ('Pick a day that is there.', 400),
    'GUIDE_COUNTRY_REQUIRED': ('Choose the country.', 400),
    'GUIDE_CITY_REQUIRED': ('Enter the destination city.', 400),
    'GUIDE_STATE_REQUIRED': ('Choose a US state.', 400),
    'GUIDE_TEXT_TOO_LONG': ('The city or the introduction is too long.', 400),
    'GUIDE_EMPTY':         ('Add something to the trip before publishing it.', 400),
    'NOT_PLAN_OWNER':      ('Only the owner can publish a plan.', 403),
    'GUIDE_TAKEN_DOWN':    ('An admin took this guide down.', 403),
    'GUIDE_NOT_FOUND':     ('This guide is not available.', 404),
    'PLAN_NOT_FOUND':      ('Plan not found.', 404),
    'ENTRY_NOT_FOUND':     ('That entry is no longer in the guide.', 404),
    'PLAN_FULL':           ('A plan cannot have that many days.', 409),
    'COVER_UPLOAD_FAILED': ('Cover upload failed.', 502),
}


@travel_bp.errorhandler(guides.GuideError)
def _guide_error(e):
    message, status = _GUIDE_ERRORS[e.code]
    return jsonify({'ok': False, 'code': e.code, 'error': message, 'params': e.params}), status


def _drop_cover(key):
    """Best effort: a stray image is not worth failing the request for."""
    if not key:
        return
    try:
        if not r2_manager.delete_image(key):
            current_app.logger.warning('Guide cover cleanup failed')
    except Exception:
        current_app.logger.warning('Guide cover cleanup failed', exc_info=True)


def _viewer():
    user = getattr(request, 'current_user', None) or {}
    return user.get('username'), user.get('role') in ('admin', 'horizon')


@travel_bp.route('/plans/<plan_id>/guide', methods=['GET'])
@login_required
def my_guide(plan_id):
    return jsonify({'ok': True, 'guide': guides.owner_view(plan_id, request.current_user['username'])})


@travel_bp.route('/plans/<plan_id>/guide', methods=['POST'])
@login_required
def publish_guide(plan_id):
    """Form fields country (two letters), city, intro, show_notes ('1'), remove_cover ('1') and an
    optional file `cover`. Publishes, or updates the guide that is there."""
    me = request.current_user['username']
    country, city, intro = (' '.join(request.form.get(k, '').split()) for k in ('country', 'city', 'intro'))
    guides.check_publish(plan_id, me, country, city, intro)
    cover, file = None, request.files.get('cover')
    if file and file.filename:
        problem = r2_manager.check_image(file)
        if problem:
            code, message, params = problem
            return jsonify({'ok': False, 'code': code, 'error': message, 'params': params}), 400
        try:
            cover = r2_manager.upload_image(file.stream, file.filename, prefix='guides')
        except Exception:
            current_app.logger.exception('Guide cover upload failed')
            raise guides.GuideError('COVER_UPLOAD_FAILED')
    try:
        old = guides.publish(plan_id, me, country, city, intro, request.form.get('show_notes') == '1',
                             cover, request.form.get('remove_cover') == '1')
    except Exception:
        _drop_cover(cover and cover[0])
        raise
    _drop_cover(old)
    return jsonify({'ok': True, 'guide': guides.owner_view(plan_id, me)})


@travel_bp.route('/plans/<plan_id>/guide', methods=['DELETE'])
@login_required
def unpublish_guide(plan_id):
    _drop_cover(guides.unpublish(plan_id, request.current_user['username']))
    return jsonify({'ok': True})


@travel_bp.route('/guides', methods=['GET'])
@login_optional
def list_guides():
    """Open to visitors. ?country= and ?city= as /guides/places gives them; ?offset=."""
    offset = max(0, min(request.args.get('offset', 0, type=int), 100_000))
    items, more = guides.list_guides(request.args.get('country', ''), request.args.get('city', ''), offset, *_viewer())
    return jsonify({'ok': True, 'guides': items, 'has_more': more})


@travel_bp.route('/guides/places', methods=['GET'])
@login_optional
def list_guide_places():
    """`places`: where there are guides, for the search. `countries`: every
    code a guide can be published under."""
    return jsonify({'ok': True, 'places': guides.list_places(_viewer()[1]), 'countries': guides.COUNTRIES})


@travel_bp.route('/guides/<guide_id>', methods=['GET'])
@login_optional
def get_guide(guide_id):
    return jsonify({'ok': True, 'guide': guides.get_guide(guide_id, *_viewer())})


@travel_bp.route('/guides/<guide_id>/taken-down', methods=['PUT'])
@admin_required
def take_down_guide(guide_id):
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get('taken_down'), bool):
        raise guides.GuideError('INVALID_JSON')
    guides.set_taken_down(guide_id, data['taken_down'])
    return jsonify({'ok': True})


@travel_bp.route('/guides/<guide_id>/copy', methods=['POST'])
@login_required
def copy_guide(guide_id):
    """{plan_id?, name?, day?, entry_id?, to_day?}, see travel_guide_db.copy_from."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise guides.GuideError('INVALID_JSON')
    for key in ('day', 'entry_id', 'to_day'):
        if data.get(key) is not None and type(data[key]) is not int:
            raise guides.GuideError('BAD_DAY')
    for key in ('plan_id', 'name'):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise guides.GuideError('INVALID_JSON')
    plan = guides.copy_from(guide_id, request.current_user['username'], data.get('plan_id'),
                            data.get('name') or '', data.get('day'), data.get('entry_id'), data.get('to_day'))
    return jsonify({'ok': True, 'plan': plan}), 201


# ── Entries ───────────────────────────────────────────────────────────────────

@travel_bp.route('/plans/<plan_id>/entries/reorder', methods=['PUT'])
@login_required
def reorder_entries(plan_id):
    data   = request.get_json() or {}
    orders = data.get('orders', [])
    if not isinstance(orders, list):
        return jsonify({'ok': False, 'error': 'orders must be a list.'}), 400
    ok = travel_db.reorder_entries(plan_id, orders)
    if not ok:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    return jsonify({'ok': True})


@travel_bp.route('/plans/<plan_id>/entries', methods=['POST'])
@login_required
def add_entry(plan_id):
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Name is required.'}), 400
    entry = travel_db.add_entry(
        plan_id=plan_id,
        day_number=int(data.get('day_number', 1)),
        type_=data.get('type', 'other'),
        time_start=data.get('time_start', ''),
        time_end=data.get('time_end', ''),
        name=name,
        address=data.get('address', ''),
        notes=data.get('notes', ''),
        display_order=int(data.get('display_order', 0)),
    )
    if entry is None:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    return jsonify({'ok': True, 'entry': entry}), 201


@travel_bp.route('/plans/<plan_id>/entries/<entry_id>', methods=['PUT'])
@login_required
def update_entry(plan_id, entry_id):
    data    = request.get_json() or {}
    allowed = {'day_number', 'type', 'time_start', 'time_end', 'name', 'address', 'notes', 'display_order'}
    kwargs  = {k: v for k, v in data.items() if k in allowed}
    if 'day_number'    in kwargs: kwargs['day_number']    = int(kwargs['day_number'])
    if 'display_order' in kwargs: kwargs['display_order'] = int(kwargs['display_order'])
    entry = travel_db.update_entry(entry_id, plan_id, **kwargs)
    if entry is None:
        return jsonify({'ok': False, 'error': 'Entry not found.'}), 404
    return jsonify({'ok': True, 'entry': entry})


@travel_bp.route('/plans/<plan_id>/entries/<entry_id>', methods=['DELETE'])
@login_required
def delete_entry(plan_id, entry_id):
    ok = travel_db.delete_entry(entry_id, plan_id)
    if not ok:
        return jsonify({'ok': False, 'error': 'Entry not found.'}), 404
    return jsonify({'ok': True})


# ── Expenses (the plan's bill) ─────────────────────────────────────────────
# The Expenses tab speaks the same shapes as /api/bill/*, but scoped to the
# plan id so the page never has to know the bill exists. One code opens both.

def _plan_bill(plan_id):
    """The plan's bill, created on demand for plans made before this feature.

    A plan from before 2026-10-16 has bill_id = NULL. Rather than force a
    migration, the first visit to a plan's Expenses tab mints the bill — and
    records it on the plan so the next visit is a plain lookup.
    """
    from Backend.Controller import bill_db
    plan = travel_db.get_plan(plan_id)
    if not plan:
        return None
    bill_id = plan.get('bill_id')
    if bill_id and bill_db.get_bill(bill_id):
        return bill_db.get_bill(bill_id)
    # Backfill: use the plan id, same as create_plan does.
    bill = bill_db.create_bill_for_plan(plan['id'], plan['name'], plan['created_by'])
    travel_db.set_plan_bill_id(plan['id'], plan['id'])
    return bill


@travel_bp.route('/plans/<plan_id>/bill', methods=['GET'])
@login_required
def get_plan_bill(plan_id):
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    return jsonify({'ok': True, 'bill': bill})


@travel_bp.route('/plans/<plan_id>/bill/participants', methods=['POST'])
@login_required
def add_plan_participant(plan_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill_db.is_closed(bill['id']):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data = request.get_json() or {}
    name = (data.get('name') or '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Name is required.'}), 400
    from Backend.Controller.market_db import db_get_user, get_friends
    candidates = {m['username']: m for m in
                  bill.get('members', []) + travel_db.plan_members(plan_id)}
    for username in get_friends(request.current_user['username']):
        if username not in candidates:
            user = db_get_user(username)
            if user:
                candidates[username] = user
    matches = [u for u in candidates if u.casefold() == name.casefold()]
    if not matches:
        matches = [u for u, member in candidates.items()
                   if (member.get('display_name') or '').casefold() == name.casefold()]
    if len(matches) != 1:
        return jsonify({'ok': False, 'error': 'User not found in your friends or trip members'}), 400
    linked = matches[0]
    bill_db.add_participant(bill['id'], linked, username=linked)
    travel_db.add_plan_member(plan_id, linked)
    bill_db.add_bill_member(bill['id'], linked)
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill['id']), 'linked': linked})


@travel_bp.route('/plans/<plan_id>/bill/participants/<name>', methods=['DELETE'])
@login_required
def remove_plan_participant(plan_id, name):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill_db.is_closed(bill['id']):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    bill_db.remove_participant(bill['id'], name)
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill['id'])})


@travel_bp.route('/plans/<plan_id>/bill/expenses', methods=['POST'])
@login_required
def add_plan_expense(plan_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill_db.is_closed(bill['id']):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data        = request.get_json() or {}
    desc        = (data.get('desc') or '').strip()
    paid_by     = (data.get('paidBy') or '').strip()
    split_among = data.get('splitAmong', [])
    spent_at    = _parse_spent_at(data.get('spentAt'))
    category    = (data.get('category') or '').strip() or bill_db.DEFAULT_EXPENSE_CATEGORY
    if category not in bill_db.EXPENSE_CATEGORIES:
        category = bill_db.DEFAULT_EXPENSE_CATEGORY
    if not desc:
        return jsonify({'ok': False, 'error': 'Description is required.'}), 400
    try:
        amount = float(data.get('amount'))
        assert amount > 0
    except Exception:
        return jsonify({'ok': False, 'error': 'Invalid amount.'}), 400
    if not paid_by or not split_among:
        return jsonify({'ok': False, 'error': 'paidBy and splitAmong are required.'}), 400
    expense = bill_db.add_expense(bill['id'], desc, amount, paid_by, split_among, spent_at, category)
    return jsonify({'ok': True, 'expense': expense, 'bill': bill_db.get_bill(bill['id'])}), 201


@travel_bp.route('/plans/<plan_id>/bill/expenses/<expense_id>', methods=['PUT'])
@login_required
def update_plan_expense(plan_id, expense_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill_db.is_closed(bill['id']):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data        = request.get_json() or {}
    desc        = (data.get('desc') or '').strip()
    paid_by     = (data.get('paidBy') or '').strip()
    split_among = data.get('splitAmong', [])
    spent_at    = _parse_spent_at(data.get('spentAt'))
    category    = (data.get('category') or '').strip() or bill_db.DEFAULT_EXPENSE_CATEGORY
    if category not in bill_db.EXPENSE_CATEGORIES:
        category = bill_db.DEFAULT_EXPENSE_CATEGORY
    if not desc:
        return jsonify({'ok': False, 'error': 'Description is required.'}), 400
    try:
        amount = float(data.get('amount'))
        assert amount > 0
    except Exception:
        return jsonify({'ok': False, 'error': 'Invalid amount.'}), 400
    if not paid_by or not split_among:
        return jsonify({'ok': False, 'error': 'paidBy and splitAmong are required.'}), 400
    expense = bill_db.update_expense(bill['id'], expense_id, desc, amount, paid_by, split_among, spent_at, category)
    if not expense:
        return jsonify({'ok': False, 'error': 'Expense not found.'}), 404
    return jsonify({'ok': True, 'expense': expense, 'bill': bill_db.get_bill(bill['id'])})


@travel_bp.route('/plans/<plan_id>/bill/expenses/<expense_id>', methods=['DELETE'])
@login_required
def delete_plan_expense(plan_id, expense_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill_db.is_closed(bill['id']):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    ok = bill_db.delete_expense(bill['id'], expense_id)
    if not ok:
        return jsonify({'ok': False, 'error': 'Expense not found.'}), 404
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill['id'])})


@travel_bp.route('/friends', methods=['GET'])
@login_required
def plan_friend_options():
    """Friends for the participant picker — name to offer as a datalist.

    The picker still takes free text (Horizon's call): the group is not only
    friends, and typing "妈妈" must work. This is a convenience list, not a
    constraint.
    """
    from Backend.Controller import market_db
    from Backend.Controller.user_manager import user_manager
    me = request.current_user['username']
    users = user_manager._load_users()
    out = []
    for username in market_db.get_friends(me):
        _, u = user_manager._find_user(users, username)
        if u:
            out.append({
                'username':     u.get('username'),
                'display_name': u.get('display_name', u.get('username')),
            })
    return jsonify({'ok': True, 'friends': out})


# ── Settlement state (travel plan's bill) ─────────────────────────────────────

@travel_bp.route('/plans/<plan_id>/settlements/mark', methods=['POST'])
@login_required
def mark_plan_settlement(plan_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill.get('closed_at'):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data = request.get_json() or {}
    from_name = (data.get('from') or '').strip()
    to_name   = (data.get('to') or '').strip()
    if not from_name or not to_name:
        return jsonify({'ok': False, 'error': 'from and to are required.'}), 400
    res = bill_db.mark_settlement(bill, request.current_user['username'], from_name, to_name)
    if res == 'notx':
        return jsonify({'ok': False, 'error': 'No such transfer in the current settlement.'}), 400
    if res == 'forbidden':
        return jsonify({'ok': False, 'error': 'Only the payer can mark this transfer.'}), 403
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill['id'])})


@travel_bp.route('/plans/<plan_id>/settlements/confirm', methods=['POST'])
@login_required
def confirm_plan_settlement(plan_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if bill.get('closed_at'):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data = request.get_json() or {}
    from_name = (data.get('from') or '').strip()
    to_name   = (data.get('to') or '').strip()
    if not from_name or not to_name:
        return jsonify({'ok': False, 'error': 'from and to are required.'}), 400
    res = bill_db.confirm_settlement(bill, request.current_user['username'], from_name, to_name)
    if res == 'forbidden':
        return jsonify({'ok': False, 'error': 'Only the receiver can confirm this transfer.'}), 403
    if res == 'closed':
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    if res == 'notpending':
        return jsonify({'ok': False, 'error': 'Wait for the payer to mark this transfer first.'}), 409
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill['id'])})


@travel_bp.route('/plans/<plan_id>/close', methods=['POST'])
@login_required
def close_plan_bill(plan_id):
    from Backend.Controller import bill_db
    bill = _plan_bill(plan_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Plan not found.'}), 404
    if not bill_db.close_bill(bill['id'], request.current_user['username']):
        return jsonify({'ok': False, 'error': 'Only the creator can close, and only after every transfer is confirmed.'}), 409
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill['id'])})
