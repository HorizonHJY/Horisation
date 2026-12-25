"""
bill_controller.py
Flask Blueprint for the Bill Split feature.
All routes require login. Bills are shared by bill ID (e.g. "ABC123") -
anyone with the ID can view and edit.
"""

from flask import Blueprint, request, jsonify
from Backend.Controller.auth_controller import login_required
from Backend.Controller import bill_db

bill_bp = Blueprint('bill', __name__, url_prefix='/api/bill')

# Shown in place of an account whose display name is blank. The ledger is
# rendered to everyone on the bill, so the username never stands in for a
# missing label. Matches the front end's `common.member` and the same
# fallback in farm_db; translating it would make the stored participant name
# depend on the adder's locale, so it is deliberately one fixed string. The
# member list needs the same answer, so the constant lives in `bill_db`.
PARTICIPANT_FALLBACK_NAME = bill_db.MEMBER_FALLBACK_NAME


def _parse_spent_at(value):
    """YYYY-MM-DD from the client; a bad value simply leaves the day empty."""
    from datetime import date
    if not value:
        return date.today()
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return date.today()


# ── Bills ─────────────────────────────────────────────────────────────────────

@bill_bp.route('/bills', methods=['POST'])
@login_required
def create_bill():
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Bill name is required.'}), 400
    bill = bill_db.create_bill(name, request.current_user['username'])
    return jsonify({'ok': True, 'bill': bill}), 201


@bill_bp.route('/my', methods=['GET'])
@login_required
def my_bills():
    bills = bill_db.get_my_bills(request.current_user['username'])
    return jsonify({'ok': True, 'bills': bills})


@bill_bp.route('/bills/<bill_id>', methods=['GET'])
@login_required
def get_bill(bill_id):
    bill = bill_db.get_bill(bill_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    return jsonify({'ok': True, 'bill': bill})


@bill_bp.route('/bills/<bill_id>/join', methods=['POST'])
@login_required
def join_bill(bill_id):
    """Join a shared bill so it stays in my list. Idempotent."""
    bill = bill_db.add_bill_member(bill_id, request.current_user['username'])
    if not bill:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    return jsonify({'ok': True, 'bill': bill})


@bill_bp.route('/bills/<bill_id>', methods=['PUT'])
@login_required
def update_bill(bill_id):
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Name cannot be empty.'}), 400
    ok = bill_db.update_bill_name(bill_id, name)
    if not ok:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    return jsonify({'ok': True})


@bill_bp.route('/bills/<bill_id>', methods=['DELETE'])
@login_required
def delete_bill(bill_id):
    ok = bill_db.delete_bill(bill_id, request.current_user['username'])
    if not ok:
        return jsonify({'ok': False, 'error': 'Bill not found or permission denied.'}), 404
    return jsonify({'ok': True})


# ── Participants ──────────────────────────────────────────────────────────────

@bill_bp.route('/bills/<bill_id>/participants', methods=['POST'])
@login_required
def add_participant(bill_id):
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'ok': False, 'error': 'Name is required.'}), 400
    if bill_db.is_closed(bill_id):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    ok = bill_db.add_participant(bill_id, name)
    if not ok:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    return jsonify({'ok': True})


@bill_bp.route('/bills/<bill_id>/participants/friend', methods=['POST'])
@login_required
def add_friend_participant(bill_id):
    """Add one of my friends to this bill, as a participant *and* as a member.

    A participant is a free-text name in the ledger; a member is an account
    that can open the ledger from its own bill list. The friend picker needs
    both, so this route is the only place the two are written together.

    The account comes from the JSON body, never from a path segment, and the
    only accepted value is a username `market_db.are_friends` confirms is the
    caller's friend — a bill id on its own can therefore not be used to hand
    ledger access to an arbitrary account. The participant name is the
    friend's display name and nothing else: a username is a login, and this
    ledger is rendered to everyone on the bill, so a blank display name reads
    as the neutral `PARTICIPANT_FALLBACK_NAME` rather than leaking the
    account.

    The name is read with `market_db.db_display_name`, not from
    `db_get_user`: the legacy user serializer substitutes the username for a
    blank display name, so reading the name off that dict would hand back the
    login and the fallback above would never fire. `db_get_user` is kept for
    the one thing it is still needed for here — proving the account exists.

    Because participants are keyed by name, two friends who both left their
    display name blank would collide on the one neutral row and silently
    share a balance. Rather than merge two people's money, the second add is
    refused with a 409 (`PARTICIPANT_NAME_TAKEN`); either person can set a
    display name and be added under it. Re-adding somebody who is already a
    member of this bill stays idempotent, so the guard never breaks R6.
    """
    from Backend.Controller.market_db import are_friends, db_display_name, db_get_user
    data     = request.get_json() or {}
    username = (data.get('username') or '').strip()
    if not username:
        return jsonify({'ok': False, 'error': 'username is required.'}), 400
    bill = bill_db.get_bill(bill_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    if bill_db.is_closed(bill_id):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    me = request.current_user['username']
    if username == me or not are_friends(me, username):
        return jsonify({'ok': False, 'error': 'Not in your friends.'}), 400
    if not db_get_user(username):
        return jsonify({'ok': False, 'error': 'Not in your friends.'}), 400
    name = (db_display_name(username) or '').strip() or PARTICIPANT_FALLBACK_NAME
    # The neutral row is shared ground: if it is already on the ledger for
    # somebody who is not this account, adding this one would pool the two
    # balances under a single name. Someone already linked to the bill is the
    # same person being added twice, which stays a no-op.
    linked = {m['username'] for m in (bill.get('members') or [])}
    if (name == PARTICIPANT_FALLBACK_NAME
            and name in (bill.get('participants') or [])
            and username not in linked):
        return jsonify({'ok': False, 'code': 'PARTICIPANT_NAME_TAKEN',
                        'error': 'That participant name is already taken. '
                                 'Ask them to set a display name first.'}), 409
    # Both writes are idempotent: the participant is deduplicated by name and
    # bill_members has a UNIQUE(bill_id, username).
    if not bill_db.add_participant(bill_id, name, username=username):
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    bill_db.add_bill_member(bill_id, username)
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill_id), 'participant': name})


def _member_gate(bill_id, target_username=None):
    """Guard a member mutation. Returns a response to send, or None to go on.

    The order below is the contract, and the tests pin it: bill 404, closed
    409, permission 403, and only then whatever the row itself says. A caller
    who is neither the ledger's creator nor the account on the row gets the
    403 before any row lookup, so the reply cannot be read as a yes/no on who
    is on somebody else's bill.
    """
    res = bill_db.member_mutation_gate(
        bill_id, request.current_user['username'], target_username)
    if res == 'nobill':
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    if res == 'closed':
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    if res == 'forbidden':
        return jsonify({'ok': False, 'code': 'NOT_BILL_OWNER',
                        'error': 'Only the creator of this ledger can change '
                                 'its members.'}), 403
    return None


@bill_bp.route('/bills/<bill_id>/participants/<name>', methods=['PATCH'])
@login_required
def rename_participant(bill_id, name):
    """Rename a guest row, carrying its expenses and transfers with it.

    Only a guest: an account's name belongs to its profile, is what every
    other screen shows, and a ledger-only alias would read as a second person.
    A name another row already uses is a 409 rather than a merge — the two
    would pool their balances under one label.

    Only the ledger's creator renames a guest, because a guest is nobody's
    own row to defend. The gate still resolves the account behind the name,
    so somebody renaming their *own* account row is told why that is refused
    instead of being told it is not their ledger.
    """
    data = request.get_json() or {}
    new_name = (data.get('name') or '').strip()
    if not new_name:
        return jsonify({'ok': False, 'error': 'Name is required.'}), 400
    denied = _member_gate(bill_id, bill_db.participant_account(bill_id, name))
    if denied:
        return denied
    res = bill_db.rename_participant(bill_id, name, new_name)
    if res == 'nobill':
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    if res == 'closed':
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    if res == 'nosuch':
        return jsonify({'ok': False, 'error': 'No such member.'}), 404
    if res == 'account':
        return jsonify({'ok': False, 'code': 'ACCOUNT_NAME_READONLY',
                        'error': 'An account member is named by its profile.'}), 409
    if res == 'taken':
        return jsonify({'ok': False, 'code': 'PARTICIPANT_NAME_TAKEN',
                        'error': 'That name is already on this bill.'}), 409
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill_id)})


@bill_bp.route('/bills/<bill_id>/participants/<name>', methods=['DELETE'])
@login_required
def remove_participant(bill_id, name):
    """Remove a guest row: a name in this ledger, and nothing else.

    A name is only a safe key for a guest. Two people can render as the same
    string — a share-link account whose profile says "Jamie" and a guest
    somebody typed as "Jamie" — so a route keyed by name cannot tell which of
    them the caller meant, and guessing once cost an account its access.
    Accounts are therefore refused here and removed by username instead; the
    reply says so rather than quietly removing the other row.

    A name an expense still points at is refused, because dropping it would
    re-split that money between the people left.
    """
    denied = _member_gate(bill_id, bill_db.participant_account(bill_id, name))
    if denied:
        return denied
    res = bill_db.remove_guest(bill_id, name)
    if res == 'nobill':
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    if res == 'closed':
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    if res == 'account':
        return jsonify({'ok': False, 'code': 'ACCOUNT_DELETE_BY_USERNAME',
                        'error': 'That name belongs to an account; remove it '
                                 'by username.'}), 409
    if res == 'inuse':
        return jsonify({'ok': False, 'code': 'PARTICIPANT_IN_USE',
                        'error': 'That member is part of an expense.'}), 409
    # 'nosuch' included: already gone is the state the caller asked for.
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill_id)})


@bill_bp.route('/bills/<bill_id>/members/<username>', methods=['DELETE'])
@login_required
def remove_account_member(bill_id, username):
    """Remove an account from this ledger: its name and its access, by username.

    A username is nobody else's, so this route hits exactly the row the caller
    pointed at even when somebody on the bill renders under the same label.
    Either the creator removes the account, or the account removes itself —
    which is how a person leaves a bill they were added to.

    The creator cannot be removed, and a 409 for an expense that still points
    at the name happens before any write, so access is never revoked halfway.
    """
    denied = _member_gate(bill_id, username)
    if denied:
        return denied
    res = bill_db.remove_account(bill_id, username)
    if res == 'nobill':
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    if res == 'closed':
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    if res == 'owner':
        return jsonify({'ok': False, 'code': 'MEMBER_IS_OWNER',
                        'error': 'The creator cannot be removed.'}), 403
    if res == 'inuse':
        return jsonify({'ok': False, 'code': 'PARTICIPANT_IN_USE',
                        'error': 'That member is part of an expense.'}), 409
    # 'nosuch' included: already gone is the state the caller asked for.
    return jsonify({'ok': True, 'bill': bill_db.get_bill(bill_id)})


# ── Expenses ──────────────────────────────────────────────────────────────────

@bill_bp.route('/bills/<bill_id>/expenses', methods=['POST'])
@login_required
def add_expense(bill_id):
    if bill_db.is_closed(bill_id):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data       = request.get_json() or {}
    desc       = data.get('desc', '').strip()
    amount     = data.get('amount')
    paid_by    = data.get('paidBy', '').strip()
    split_among = data.get('splitAmong', [])
    spent_at    = _parse_spent_at(data.get('spentAt'))
    category    = (data.get('category') or '').strip() or bill_db.DEFAULT_EXPENSE_CATEGORY
    if category not in bill_db.EXPENSE_CATEGORIES:
        category = bill_db.DEFAULT_EXPENSE_CATEGORY
    if not desc:
        return jsonify({'ok': False, 'error': 'Description is required.'}), 400
    try:
        amount = float(amount)
        assert amount > 0
    except Exception:
        return jsonify({'ok': False, 'error': 'Invalid amount.'}), 400
    if not paid_by or not split_among:
        return jsonify({'ok': False, 'error': 'paidBy and splitAmong are required.'}), 400
    expense = bill_db.add_expense(bill_id, desc, amount, paid_by, split_among, spent_at, category)
    if expense is None:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
    return jsonify({'ok': True, 'expense': expense}), 201


@bill_bp.route('/bills/<bill_id>/expenses/<expense_id>', methods=['PUT'])
@login_required
def update_expense(bill_id, expense_id):
    if bill_db.is_closed(bill_id):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    data        = request.get_json() or {}
    desc        = data.get('desc', '').strip()
    amount      = data.get('amount')
    paid_by     = data.get('paidBy', '').strip()
    split_among = data.get('splitAmong', [])
    spent_at    = _parse_spent_at(data.get('spentAt'))
    category    = (data.get('category') or '').strip() or bill_db.DEFAULT_EXPENSE_CATEGORY
    if category not in bill_db.EXPENSE_CATEGORIES:
        category = bill_db.DEFAULT_EXPENSE_CATEGORY
    if not desc:
        return jsonify({'ok': False, 'error': 'Description is required.'}), 400
    try:
        amount = float(amount)
        assert amount > 0
    except Exception:
        return jsonify({'ok': False, 'error': 'Invalid amount.'}), 400
    if not paid_by or not split_among:
        return jsonify({'ok': False, 'error': 'paidBy and splitAmong are required.'}), 400
    expense = bill_db.update_expense(bill_id, expense_id, desc, amount, paid_by, split_among, spent_at, category)
    if expense is None:
        return jsonify({'ok': False, 'error': 'Expense not found.'}), 404
    return jsonify({'ok': True, 'expense': expense})


@bill_bp.route('/bills/<bill_id>/expenses/<expense_id>', methods=['DELETE'])
@login_required
def delete_expense(bill_id, expense_id):
    if bill_db.is_closed(bill_id):
        return jsonify({'ok': False, 'error': 'Ledger is closed.'}), 409
    ok = bill_db.delete_expense(bill_id, expense_id)
    if not ok:
        return jsonify({'ok': False, 'error': 'Expense not found.'}), 404
    return jsonify({'ok': True})


# ── Settlement state ──────────────────────────────────────────────────────────

def _settlement_payload(bill_id):
    bill = bill_db.get_bill(bill_id)
    return jsonify({'ok': True, 'bill': bill})


@bill_bp.route('/bills/<bill_id>/settlements/mark', methods=['POST'])
@login_required
def mark_settlement(bill_id):
    """The payer says the money left. The receiver still has to confirm."""
    bill = bill_db.get_bill(bill_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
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
    return _settlement_payload(bill_id)


@bill_bp.route('/bills/<bill_id>/settlements/confirm', methods=['POST'])
@login_required
def confirm_settlement(bill_id):
    """The receiver says the money arrived."""
    bill = bill_db.get_bill(bill_id)
    if not bill:
        return jsonify({'ok': False, 'error': 'Bill not found.'}), 404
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
    return _settlement_payload(bill_id)


@bill_bp.route('/bills/<bill_id>/close', methods=['POST'])
@login_required
def close_bill(bill_id):
    """Lock the ledger once every transfer is confirmed."""
    ok = bill_db.close_bill(bill_id, request.current_user['username'])
    if not ok:
        return jsonify({'ok': False, 'error': 'Only the creator can close, and only after every transfer is confirmed.'}), 409
    return _settlement_payload(bill_id)
