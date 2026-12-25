"""
travel_controller.py
Flask Blueprint for the Travel Planner feature.
Plans are shared by plan ID — anyone signed in with the ID can view and edit
(lightweight collaboration model). /shared/<code> is the public, read-only
side: it works logged out and never reveals the plan ID.
"""

from flask import Blueprint, request, jsonify
from Backend.Controller.auth_controller import login_required
from Backend.Controller import travel_db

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
    if plan['is_owner']:
        plan['share'] = travel_db.share_state(plan_id)
    return jsonify({'ok': True, 'plan': plan})


# ── Public link ───────────────────────────────────────────────────────────────

_SHARE_ERRORS = {
    'INVALID_JSON':      ('Send a JSON object.', 400),
    'BAD_SHARE_SETTING': ('enabled and show_notes must be true or false.', 400),
    'BAD_DAY':           ('Pick a day of that plan.', 400),
    'NOT_PLAN_OWNER':    ('Only the owner can make a plan public.', 403),
    'PLAN_NOT_FOUND':    ('Plan not found.', 404),
    'ENTRY_NOT_FOUND':   ('That entry is no longer in the shared plan.', 404),
    'SHARE_NOT_FOUND':   ('This link is not available.', 404),
}


def _err(code):
    message, status = _SHARE_ERRORS[code]
    return jsonify({'ok': False, 'code': code, 'error': message}), status


@travel_bp.route('/plans/<plan_id>/share', methods=['PUT'])
@login_required
def set_plan_share(plan_id):
    """Owner only: {enabled, show_notes?}. Off kills the link for good."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _err('INVALID_JSON')
    enabled, show_notes = data.get('enabled'), data.get('show_notes')
    if not isinstance(enabled, bool) or not (show_notes is None or isinstance(show_notes, bool)):
        return _err('BAD_SHARE_SETTING')
    plan = travel_db.get_plan(plan_id)
    if not plan:
        return _err('PLAN_NOT_FOUND')
    if plan['created_by'] != request.current_user['username']:
        return _err('NOT_PLAN_OWNER')
    return jsonify({'ok': True, 'share': travel_db.set_share(plan_id, enabled, show_notes)})


@travel_bp.route('/shared/<code>', methods=['GET'])
def get_shared_plan(code):
    """Public. The fields are an allowlist in travel_db.get_shared_plan."""
    plan = travel_db.get_shared_plan(code)
    resp, status = (jsonify({'ok': True, 'plan': plan}), 200) if plan else _err('SHARE_NOT_FOUND')
    # Turning the link off must take effect at once, everywhere.
    resp.headers['Cache-Control'] = 'no-store'
    return resp, status


@travel_bp.route('/shared/<code>/copy', methods=['POST'])
@login_required
def copy_shared_plan(code):
    plan = travel_db.copy_shared_plan(code, request.current_user['username'])
    if not plan:
        return _err('SHARE_NOT_FOUND')
    return jsonify({'ok': True, 'plan': plan}), 201


@travel_bp.route('/shared/<code>/entries/<entry_id>/copy', methods=['POST'])
@login_required
def copy_shared_entry(code, entry_id):
    """{plan_id, day_number}: add one entry to a plan the caller is on."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _err('INVALID_JSON')
    day = data.get('day_number')
    if not isinstance(day, int) or isinstance(day, bool):
        return _err('BAD_DAY')
    entry, error = travel_db.copy_shared_entry(
        code, entry_id, str(data.get('plan_id') or ''), day, request.current_user['username'])
    if error:
        return _err(error)
    return jsonify({'ok': True, 'entry': entry}), 201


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
    return jsonify({'ok': True})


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
