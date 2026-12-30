# Backend/Controller/auth_controller.py
"""
用户认证控制器
处理登录、注册、会话管理等API接口
"""

import re
import os
import io
import zipfile
from collections import deque
from datetime import datetime
from threading import Lock
from time import monotonic
from flask import Blueprint, request, jsonify, session, send_file, current_app
from functools import wraps
from .user_manager import user_manager
from Backend.Service import username as username_rules

# 创建认证蓝图
auth_bp = Blueprint('auth', __name__, url_prefix='/api/auth')


def _validate_password(password):
    """8+ chars, uppercase, lowercase, digit. Returns error string or None."""
    if len(password) < 8:
        return 'Password must be at least 8 characters'
    if not re.search(r'[A-Z]', password):
        return 'Password must contain at least one uppercase letter'
    if not re.search(r'[a-z]', password):
        return 'Password must contain at least one lowercase letter'
    if not re.search(r'\d', password):
        return 'Password must contain at least one number'
    return None

def login_required(f):
    """登录验证装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        session_token = session.get('session_token')
        if not session_token:
            return jsonify({'ok': False, 'error': 'Login required', 'code': 'LOGIN_REQUIRED'}), 401

        user_info = user_manager.validate_session(session_token)
        if not user_info:
            session.pop('session_token', None)
            return jsonify({'ok': False, 'error': 'Invalid session', 'code': 'INVALID_SESSION'}), 401

        # 将用户信息添加到request中
        request.current_user = user_info
        # Last-seen bookkeeping (once a minute per person; never raises).
        # Imported here, not at module level: several tests compile this
        # decorator on its own from the AST, so its body must be self-contained.
        from Backend.Service.activity import touch_last_seen
        touch_last_seen(user_info.get('username'))
        return f(*args, **kwargs)

    return decorated_function


def login_optional(f):
    """Guest-friendly: attaches request.current_user when signed in, else None.

    Use for GETs that must render for a logged-out visitor (Market listings,
    Message Board, Tasks, Tarot/BaZi pages). The handler decides what, if
    anything, to withhold from guests."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        request.current_user = None
        session_token = session.get('session_token')
        if session_token:
            user_info = user_manager.validate_session(session_token)
            if user_info:
                request.current_user = user_info
                from Backend.Service.activity import touch_last_seen   # see login_required
                touch_last_seen(user_info.get('username'))
            else:
                session.pop('session_token', None)
        return f(*args, **kwargs)
    return decorated_function

def horizon_required(f):
    """Only the Horizon role may curate member-readable content."""
    @wraps(f)
    @login_required
    def decorated_function(*args, **kwargs):
        if request.current_user.get('role') != 'horizon':
            return jsonify(ok=False, code='HORIZON_REQUIRED', error='Horizon permission required'), 403
        return f(*args, **kwargs)
    return decorated_function


def ai_consent_required(f):
    """For a route that sends what the member typed or uploaded to the AI
    provider: 428 AI_CONSENT_REQUIRED until they have agreed once
    (PUT /api/auth/ai-consent). Goes under @login_required.

    Read from the account row on every call, so agreeing on one device
    counts on the others at once. A session always has a row; a caller
    without one is not stopped here.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        from .market_db import db_get_user
        row = db_get_user((getattr(request, 'current_user', None) or {}).get('username') or '')
        if row is not None and not row.get('ai_consent'):
            return jsonify({'ok': False, 'code': 'AI_CONSENT_REQUIRED',
                            'error': 'Agree to the AI notice first'}), 428
        return f(*args, **kwargs)

    return decorated_function


def admin_required(f):
    """管理员权限验证装饰器"""
    @wraps(f)
    @login_required
    def decorated_function(*args, **kwargs):
        user_info = request.current_user
        if not user_manager.check_permission(user_info['username'], 'admin'):
            return jsonify({'ok': False, 'error': 'Admin permission required', 'code': 'ADMIN_REQUIRED'}), 403

        return f(*args, **kwargs)

    return decorated_function

@auth_bp.route('/login', methods=['POST'])
def login():
    """用户登录

    Every failure carries a stable `code` the login page translates
    (`auth.errors.<code>`), so a wrong password reads in the user's language
    rather than as this English sentence. A wrong password and an unknown or
    disabled account share INVALID_CREDENTIALS on purpose: telling them apart
    would let anyone probe which usernames exist.
    """
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'ok': False, 'code': 'INVALID_JSON', 'error': 'Invalid JSON data'}), 400

        username = str(data.get('username') or '').strip()
        password = data.get('password') or ''
        if not isinstance(password, str):
            password = ''

        if not username or not password:
            return jsonify({'ok': False, 'code': 'CREDENTIALS_REQUIRED',
                            'error': 'Username and password required'}), 400

        # 认证用户
        success, user_info = user_manager.authenticate_user(username, password)

        if not success:
            return jsonify({'ok': False, 'code': 'INVALID_CREDENTIALS',
                            'error': 'Invalid username or password'}), 401

        # From here on the account is named as it is stored: the typed name may
        # differ in letter case (user_manager._user_for_login).
        username = user_info['username']

        from .market_db import db_get_user
        if user_manager.is_suspended(db_get_user(username)):
            return jsonify({'ok': False, 'code': 'SUSPENDED',
                            'error': 'Account suspended'}), 403

        # 创建会话
        session_token = user_manager.create_session(username)
        session.permanent = True
        session['session_token'] = session_token

        return jsonify({
            'ok': True,
            'message': 'Login successful',
            'user': user_info,
            'session_token': session_token
        })

    except Exception:
        # The exception text can name tables and paths; keep it in the log.
        current_app.logger.exception('login failed')
        return jsonify({'ok': False, 'code': 'LOGIN_FAILED', 'error': 'Login failed'}), 500

@auth_bp.route('/logout', methods=['POST'])
@login_required
def logout():
    """用户登出"""
    try:
        session_token = session.get('session_token')
        if session_token:
            user_manager.logout_user(session_token)
            session.pop('session_token', None)

        return jsonify({'ok': True, 'message': 'Logout successful'})

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Logout failed: {str(e)}'}), 500

def _account_error(code, params=None, http_status=400):
    """A failed signup / create-user answer: stable `code` for the page to
    translate (errors.<code>), English `error` for an older client."""
    body = {'ok': False, 'code': code,
            'error': _ACCOUNT_MESSAGES.get(code) or username_rules.message_for(code, params)}
    if params:
        body['params'] = params
    return jsonify(body), http_status


_ACCOUNT_MESSAGES = {
    'INVALID_JSON': 'Invalid JSON data',
    'SIGNUP_FIELDS_REQUIRED': 'Username, password and invite code are required',
    'TERMS_REQUIRED': 'You must be 18 or older and agree to the Terms and the Privacy Policy',
    'CREDENTIALS_REQUIRED': 'Username and password required',
    'INVITE_REQUIRED': 'Invite code is required',
    'INVITE_INVALID': 'Invalid or expired invite code',
    'FORBIDDEN': 'Forbidden',
    'INVITE_CODE_NOT_FOUND': 'Invite code not found',
    'INVITE_DATE_INVALID': 'Date format must be YYYY-MM-DD',
    'INVITE_DATE_ORDER': 'valid_to must not be before valid_from',
    'INVALID_ROLE': 'Invalid role',
    'RATE_LIMITED': 'Too many requests. Please wait a moment.',
    'REGISTRATION_FAILED': 'Registration failed',
    'LOOKUP_FAILED': 'Could not check this username',
}


def _text_field(data, key):
    """A trimmed string from a JSON body; anything that is not a string is ''."""
    value = data.get(key)
    return value.strip() if isinstance(value, str) else ''


# ── Limits on the routes that can say whether a username exists ──────────────
# Sliding windows, per gunicorn worker (so up to 4x with four workers), the
# same trade-off as the farm limiter. Both routes (/username-available and
# /signup) count against two keys, and a request must fit both:
#   client       who is asking. Cloudflare's CF-Connecting-IP when present,
#                because behind Cloudflare request.remote_addr is one of its
#                edge addresses, shared by many visitors. A request that
#                reaches the origin without passing Cloudflare can forge this
#                header, so on its own this bucket is not a guarantee.
#   invite code  nothing about accounts is answered without a valid one, and
#                this bucket cannot be dodged by changing address or forging
#                the header. Counted only for codes that exist.
_RATE_WINDOW = 600              # seconds
_CHECK_PER_CLIENT = 20          # username lookups per client per window
_CHECK_PER_INVITE = 100         # username lookups per invite code per window
_SIGNUP_PER_CLIENT = 10         # signup submits per client per window
_SIGNUP_PER_INVITE = 40         # signup submits per invite code per window
_RATE_MAX_CLIENTS = 5000        # client keys kept; past this the oldest is dropped
_rate_hits = {}
_rate_lock = Lock()
_rate_last_prune = 0.0


def _client_key():
    return (request.headers.get('CF-Connecting-IP') or request.remote_addr or 'unknown')[:64]


def _rate_allow(*buckets):
    """buckets: (key, cap) pairs. Counts one hit in each only if every bucket
    has room; False when any is full."""
    global _rate_last_prune
    now = monotonic()
    floor = now - _RATE_WINDOW
    with _rate_lock:
        if now - _rate_last_prune >= _RATE_WINDOW:
            for key, hits in list(_rate_hits.items()):
                while hits and hits[0] <= floor:
                    hits.popleft()
                if not hits:
                    del _rate_hits[key]
            _rate_last_prune = now
        queues = []
        for key, cap in buckets:
            if key not in _rate_hits and key[1] == 'client':
                # Bound the memory that made-up addresses can take, by
                # forgetting the oldest client rather than refusing a new
                # one: refusing would let anyone switch signup off for
                # everybody. Invite keys are never dropped (they exist only
                # for real codes, and they are what protects account names).
                clients = [k for k in _rate_hits if k[1] == 'client']
                for old in clients[:max(0, len(clients) - _RATE_MAX_CLIENTS + 1)]:
                    del _rate_hits[old]
            hits = _rate_hits.setdefault(key, deque())
            while hits and hits[0] <= floor:
                hits.popleft()
            if len(hits) >= cap:
                return False
            queues.append(hits)
        for hits in queues:
            hits.append(now)
        return True


@auth_bp.route('/register', methods=['POST'])
@admin_required  # 只有管理员可以注册新用户
def register():
    """用户注册（管理员功能）. Same username rule as /signup: both go through
    user_manager.create_user_coded. Failures carry `code`."""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _account_error('INVALID_JSON')

        username = _text_field(data, 'username')
        password = data.get('password') if isinstance(data.get('password'), str) else ''
        role = data.get('role', 'user')
        email = _text_field(data, 'email')
        display_name = _text_field(data, 'display_name')

        if not username or not password:
            return _account_error('CREDENTIALS_REQUIRED')

        pw_err = _validate_password(password)
        if pw_err:
            return jsonify({'ok': False, 'error': pw_err}), 400

        success, code, params = user_manager.create_user_coded(
            username=username, password=password, role=role,
            email=email, display_name=display_name
        )

        if not success:
            return _account_error(code, params, 409 if code == 'USERNAME_TAKEN' else 400)

        return jsonify({'ok': True, 'message': f'User {username} created successfully'})

    except Exception:
        current_app.logger.exception('register failed')
        return _account_error('REGISTRATION_FAILED', http_status=500)


@auth_bp.route('/username-available', methods=['POST'])
def username_available():
    """Is this username free? For the signup page, as the name is typed.

    POST so the invite code stays out of URLs and access logs. Nothing about
    existing accounts is answered without a valid invite code, and lookups are
    capped per client and per invite code, so this cannot be used to list who
    has an account. /signup checks everything again on submit.

    200 {ok, available: true}
    200 {ok, available: false, code, params?}   rule broken or name taken
    400 INVITE_REQUIRED · 403 INVITE_INVALID · 429 RATE_LIMITED · 500 LOOKUP_FAILED
    """
    from .market_db import validate_invite_code
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _account_error('INVALID_JSON')
        username = _text_field(data, 'username')
        invite_code = _text_field(data, 'invite_code')
        if not invite_code:
            return _account_error('INVITE_REQUIRED')
        if not _rate_allow((('check', 'client', _client_key()), _CHECK_PER_CLIENT)):
            return _account_error('RATE_LIMITED', http_status=429)
        if not validate_invite_code(invite_code):
            return _account_error('INVITE_INVALID', http_status=403)
        # Only real codes get a bucket, so made-up ones cannot grow the table.
        if not _rate_allow((('check', 'invite', invite_code), _CHECK_PER_INVITE)):
            return _account_error('RATE_LIMITED', http_status=429)

        problem = username_rules.username_problem(username)
        if problem:
            code, params = problem
            body = {'ok': True, 'available': False, 'code': code}
            if params:
                body['params'] = params
            return jsonify(body)
        if user_manager.username_taken(username):
            return jsonify({'ok': True, 'available': False, 'code': 'USERNAME_TAKEN'})
        return jsonify({'ok': True, 'available': True})
    except Exception:
        current_app.logger.exception('username lookup failed')
        return _account_error('LOOKUP_FAILED', http_status=500)


def _consent_route(kind):
    from .market_db import db_mark_consent
    username = request.current_user['username']
    if not db_mark_consent(username, kind):
        return jsonify({'ok': False, 'code': 'USER_NOT_FOUND', 'error': 'User not found'}), 404
    token = session.get('session_token')
    return jsonify({'ok': True, 'user': user_manager.validate_session(token)})


@auth_bp.route('/accept-terms', methods=['PUT'])
@login_required
def accept_terms():
    """An account from before the Terms agrees to them (the consent gate)."""
    return _consent_route('terms')


@auth_bp.route('/ai-consent', methods=['PUT'])
@login_required
def ai_consent():
    """One-time agreement that questions, birth data and photos sent to the
    AI features are processed by the AI provider."""
    return _consent_route('ai')


@auth_bp.route('/signup', methods=['POST'])
def signup():
    """Public self-registration — requires a valid invite code.

    Failures carry `code` (errors.<code> on the page). The password sentence
    is the one exception: the page checks the same rule before submitting.
    """
    from .market_db import validate_invite_code, db_mark_consent as market_db_mark_consent
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _account_error('INVALID_JSON')
        username     = _text_field(data, 'username')
        password     = data.get('password') if isinstance(data.get('password'), str) else ''
        display_name = _text_field(data, 'display_name')
        invite_code  = _text_field(data, 'invite_code')

        if not username or not password or not invite_code:
            return _account_error('SIGNUP_FIELDS_REQUIRED')
        # The box on the form: 18 or older, Terms and Privacy Policy. Only
        # the JSON value true counts.
        if data.get('accepted_terms') is not True:
            return _account_error('TERMS_REQUIRED')
        pw_err = _validate_password(password)
        if pw_err:
            return jsonify({'ok': False, 'error': pw_err}), 400
        # A submit also says whether a name is taken, so it is capped too.
        if not _rate_allow((('signup', 'client', _client_key()), _SIGNUP_PER_CLIENT)):
            return _account_error('RATE_LIMITED', http_status=429)
        if not validate_invite_code(invite_code):
            return _account_error('INVITE_INVALID', http_status=403)
        if not _rate_allow((('signup', 'invite', invite_code), _SIGNUP_PER_INVITE)):
            return _account_error('RATE_LIMITED', http_status=429)

        success, code, params = user_manager.create_user_coded(
            username=username, password=password, role='user',
            display_name=display_name or username,
        )
        if not success:
            return _account_error(code, params, 409 if code == 'USERNAME_TAKEN' else 400)
        market_db_mark_consent(username, 'terms')

        # Auto-login
        session_token = user_manager.create_session(username)
        session.permanent = True
        session['session_token'] = session_token
        _, user_info = user_manager.authenticate_user(username, password)
        return jsonify({'ok': True, 'user': user_info})
    except Exception:
        current_app.logger.exception('signup failed')
        return _account_error('REGISTRATION_FAILED', http_status=500)


# ── Invite code management (horizon only) ─────────────────────────────────────

@auth_bp.route('/invite-codes', methods=['GET'])
@login_required
def list_invite_codes():
    if request.current_user['username'] != 'horizon':
        return jsonify({'ok': False, 'error': 'Forbidden'}), 403
    from .market_db import get_invite_codes
    return jsonify({'ok': True, 'codes': get_invite_codes()})


@auth_bp.route('/invite-codes', methods=['POST'])
@login_required
def create_invite_code():
    if request.current_user['username'] != 'horizon':
        return jsonify({'ok': False, 'error': 'Forbidden'}), 403
    from .market_db import create_invite_code as db_create_invite_code
    from datetime import datetime
    data       = request.get_json() or {}
    code       = data.get('code', '').strip()
    valid_from = data.get('valid_from', '')
    valid_to   = data.get('valid_to', '')
    if not code or not valid_from or not valid_to:
        return jsonify({'ok': False, 'error': 'code, valid_from and valid_to are required'}), 400
    try:
        vf = datetime.strptime(valid_from, '%Y-%m-%d')
        vt = datetime.strptime(valid_to,   '%Y-%m-%d').replace(hour=23, minute=59, second=59)
    except ValueError:
        return jsonify({'ok': False, 'error': 'Date format must be YYYY-MM-DD'}), 400
    if vt < vf:
        return jsonify({'ok': False, 'error': 'valid_to must be after valid_from'}), 400
    result = db_create_invite_code(code, vf, vt, request.current_user['username'])
    if result is None:
        return jsonify({'ok': False, 'error': 'Invite code already exists'}), 409
    return jsonify({'ok': True, 'invite_code': result})


@auth_bp.route('/invite-codes/<int:code_id>', methods=['PATCH'])
@login_required
def extend_invite_code(code_id):
    """Change when a code ends: `{valid_to: 'YYYY-MM-DD'}`. Only that column.

    The day counts through 23:59:59 UTC, exactly as on create, and an expired
    code works again once its new end is in the future.

    400 INVALID_JSON / INVITE_DATE_INVALID / INVITE_DATE_ORDER (before the
    start date) · 403 FORBIDDEN · 404 INVITE_CODE_NOT_FOUND
    """
    if request.current_user['username'] != 'horizon':
        return _account_error('FORBIDDEN', http_status=403)
    from .market_db import set_invite_code_end
    from datetime import datetime
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _account_error('INVALID_JSON')
    try:
        valid_to = datetime.strptime(_text_field(data, 'valid_to'), '%Y-%m-%d').replace(hour=23, minute=59, second=59)
    except ValueError:
        return _account_error('INVITE_DATE_INVALID')
    result, problem = set_invite_code_end(code_id, valid_to)
    if problem:
        return _account_error(problem, http_status=404 if problem == 'INVITE_CODE_NOT_FOUND' else 400)
    return jsonify({'ok': True, 'invite_code': result})


@auth_bp.route('/invite-codes/<int:code_id>', methods=['DELETE'])
@login_required
def delete_invite_code(code_id):
    if request.current_user['username'] != 'horizon':
        return jsonify({'ok': False, 'error': 'Forbidden'}), 403
    from .market_db import delete_invite_code as db_delete_invite_code
    if not db_delete_invite_code(code_id):
        return jsonify({'ok': False, 'error': 'Not found'}), 404
    return jsonify({'ok': True})

@auth_bp.route('/profile', methods=['GET'])
@login_required
def get_profile():
    """获取当前用户信息"""
    try:
        user_info = request.current_user
        return jsonify({
            'ok': True,
            'user': user_info
        })

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Failed to get profile: {str(e)}'}), 500

@auth_bp.route('/xp', methods=['GET'])
@login_required
def get_xp():
    """经验值 + 等级 for the signed-in person: total, level, the next step,
    the daily-card streak and the hidden 土著 tag."""
    from Backend.Controller import xp_db
    from Backend.Controller.market_db import db_get_user
    me = request.current_user['username']
    # The session dict has no created_at; the tag needs the row.
    u = db_get_user(me) or {}
    return jsonify({'ok': True, **xp_db.summary(me, u.get('created_at'))})


@auth_bp.route('/check-session', methods=['GET'])
def check_session():
    """检查会话状态"""
    try:
        # Reported whether or not anyone is signed in, because the client needs
        # to badge a local instance before login too.
        local_dev = bool(current_app.config.get('LOCAL_DEV', False))

        session_token = session.get('session_token')
        if not session_token:
            return jsonify({'ok': False, 'logged_in': False, 'error': 'No session',
                            'local_dev': local_dev})

        user_info = user_manager.validate_session(session_token)
        if not user_info:
            session.pop('session_token', None)
            return jsonify({'ok': False, 'logged_in': False, 'error': 'Invalid session',
                            'local_dev': local_dev})

        return jsonify({
            'ok': True,
            'logged_in': True,
            'user': user_info,
            'local_dev': local_dev
        })

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Session check failed: {str(e)}'}), 500

@auth_bp.route('/users', methods=['GET'])
@admin_required
def list_users():
    """列出所有用户（管理员功能）"""
    try:
        users = user_manager.list_users()
        return jsonify({
            'ok': True,
            'users': users
        })

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Failed to list users: {str(e)}'}), 500

@auth_bp.route('/users/<username>/role', methods=['PUT'])
@admin_required
def update_user_role(username):
    """更新用户角色（管理员功能）"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'ok': False, 'error': 'Invalid JSON data'}), 400

        new_role = data.get('role')
        if not new_role:
            return jsonify({'ok': False, 'error': 'Role required'}), 400

        success, message = user_manager.update_user_role(username, new_role)

        if not success:
            return jsonify({'ok': False, 'error': message}), 400

        return jsonify({'ok': True, 'message': message})

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Failed to update role: {str(e)}'}), 500

@auth_bp.route('/users/<username>/status', methods=['PUT'])
@admin_required
def update_user_status(username):
    """更新用户状态（管理员功能）"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'ok': False, 'error': 'Invalid JSON data'}), 400

        is_active = data.get('is_active')
        if is_active is None:
            return jsonify({'ok': False, 'error': 'is_active required'}), 400

        if is_active:
            success, message = user_manager.activate_user(username)
        else:
            success, message = user_manager.deactivate_user(username)

        if not success:
            return jsonify({'ok': False, 'error': message}), 400

        return jsonify({'ok': True, 'message': message})

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Failed to update status: {str(e)}'}), 500

@auth_bp.route('/users/<username>/fx', methods=['PUT'])
@admin_required
def update_user_fx(username):
    """Toggle FX posting qualification for a user (admin only)."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'ok': False, 'error': 'Invalid JSON data'}), 400

        qualified = data.get('qualified')
        if qualified is None:
            return jsonify({'ok': False, 'error': 'qualified required'}), 400

        success, message = user_manager.update_user_fx(username, bool(qualified))
        if not success:
            return jsonify({'ok': False, 'error': message}), 400

        return jsonify({'ok': True, 'fx_qualified': bool(qualified), 'message': message})

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Failed to update FX qualification: {str(e)}'}), 500

@auth_bp.route('/profile', methods=['PUT'])
@login_required
def update_own_profile():
    """User updates their own display name, email, and/or contact_info."""
    data            = request.get_json() or {}
    display_name    = data.get('display_name', '').strip() or None
    email           = data.get('email', '').strip() or None
    contact_info    = data.get('contact_info')   # None = don't update; '' = clear
    contact_hidden  = data.get('contact_hidden') # None = don't update; bool = set
    wechat          = data.get('wechat')         # None = don't update; '' = clear
    phone           = data.get('phone')          # None = don't update; '' = clear
    address         = data.get('address')        # None = don't update; '' = clear
    postal_code     = data.get('postal_code')    # None = don't update; '' = clear
    bio_raw         = data.get('bio')            # None = don't update; '' = clear
    bio = None
    if bio_raw is not None:
        bio = str(bio_raw).strip()
        if len(bio) > 120:
            return jsonify({'ok': False, 'error': 'Bio cannot exceed 120 characters.'}), 400
    gender = data.get('gender')                  # None = don't update; '' = unset
    if gender is not None:
        from .market_db import GENDERS
        if not isinstance(gender, str) or gender not in GENDERS:
            return jsonify({'ok': False, 'error': 'Unknown gender option.'}), 400
    birthday = data.get('birthday')              # None = don't update; '' = clear
    if birthday is not None:
        if not isinstance(birthday, str):
            return jsonify({'ok': False, 'error': 'Birthday must be a date (YYYY-MM-DD).'}), 400
        birthday = birthday.strip()
        if birthday:
            from datetime import date
            try:
                birthday = date.fromisoformat(birthday)
            except ValueError:
                return jsonify({'ok': False, 'error': 'Birthday must be a date (YYYY-MM-DD).'}), 400
            if birthday > date.today():
                return jsonify({'ok': False, 'error': 'Birthday cannot be in the future.'}), 400
            if birthday.year < 1900:
                return jsonify({'ok': False, 'error': 'Birthday must be after 1900.'}), 400
    zodiac_visible = data.get('zodiac_visible')  # None = don't update
    if zodiac_visible is not None and not isinstance(zodiac_visible, bool):
        return jsonify({'ok': False, 'error': 'zodiac_visible must be a boolean.'}), 400
    if display_name is None and email is None and contact_info is None \
            and contact_hidden is None and wechat is None and phone is None \
            and address is None and postal_code is None and bio is None \
            and gender is None and birthday is None and zodiac_visible is None:
        return jsonify({'ok': False, 'error': 'Nothing to update'}), 400
    username = request.current_user['username']
    success, message = user_manager.update_user_profile(
        username, display_name=display_name, email=email,
        contact_info=contact_info, contact_hidden=contact_hidden,
        wechat=wechat, phone=phone, address=address, postal_code=postal_code,
        bio=bio, gender=gender, birthday=birthday, zodiac_visible=zodiac_visible,
    )
    if not success:
        return jsonify({'ok': False, 'error': message}), 400
    # Hand back what the header needs to update in place: the sign follows
    # the birthday that was just saved (or disappears with it).
    from Backend.Service.zodiac import zodiac_for
    from Backend.Controller.market_db import db_get_user
    saved = db_get_user(username) or {}
    return jsonify({'ok': True, 'message': message,
                    'gender': saved.get('gender', '') or '',
                    'birthday': saved.get('birthday', '') or '',
                    'zodiac': zodiac_for(saved.get('birthday')),
                    'zodiac_visible': bool(saved.get('zodiac_visible', True))})


@auth_bp.route('/avatar', methods=['POST'])
@login_required
def upload_avatar():
    """User uploads their own avatar image."""
    from Backend.Controller.r2_manager import upload_avatar as r2_upload_avatar
    file = request.files.get('avatar')
    if not file or not file.filename:
        return jsonify({'ok': False, 'error': 'No file provided'}), 400
    import os
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ('.jpg', '.jpeg', '.png'):
        return jsonify({'ok': False, 'error': 'Only JPEG/PNG allowed'}), 400
    file.seek(0, 2)
    if file.tell() > 2 * 1024 * 1024:
        return jsonify({'ok': False, 'error': 'Avatar must be under 2MB'}), 400
    file.seek(0)
    username = request.current_user['username']
    try:
        _, avatar_url = r2_upload_avatar(file.stream, username, file.filename)
    except Exception as e:
        return jsonify({'ok': False, 'error': f'Upload failed: {str(e)}'}), 500
    user_manager.update_user_profile(username, avatar_url=avatar_url)
    return jsonify({'ok': True, 'avatar_url': avatar_url})


# Built-in SVG presets shipped in frontend/public/avatars/.
# Keep this whitelist in sync with that directory.
AVATAR_PRESETS = {
    'fox', 'cat', 'bear', 'bunny', 'owl',
    'fish', 'leaf', 'moon', 'bloom', 'star',
}


@auth_bp.route('/avatar/preset', methods=['PUT'])
@login_required
def set_avatar_preset():
    """User picks one of the built-in SVG avatars."""
    data = request.get_json() or {}
    preset = (data.get('preset') or '').strip().lower()
    if preset not in AVATAR_PRESETS:
        return jsonify({'ok': False, 'error': 'Unknown preset'}), 400
    avatar_url = f'/avatars/{preset}.svg'
    username = request.current_user['username']
    user_manager.update_user_profile(username, avatar_url=avatar_url)
    return jsonify({'ok': True, 'avatar_url': avatar_url})


@auth_bp.route('/password', methods=['PUT'])
@login_required
def change_own_password():
    """User changes their own password (requires current password)."""
    data = request.get_json() or {}
    current  = data.get('current_password', '')
    new_pass = data.get('new_password', '')
    if not current or not new_pass:
        return jsonify({'ok': False, 'error': 'Current and new password required'}), 400
    pw_err = _validate_password(new_pass)
    if pw_err:
        return jsonify({'ok': False, 'error': pw_err}), 400
    username = request.current_user['username']
    ok, _ = user_manager.authenticate_user(username, current)
    if not ok:
        return jsonify({'ok': False, 'error': 'Current password is incorrect'}), 403
    success, message = user_manager.reset_user_password(username, new_pass)
    if not success:
        return jsonify({'ok': False, 'error': message}), 400
    # Invalidate all sessions so the user must log in again with the new password
    from Backend.Controller.market_db import db_delete_user_sessions
    db_delete_user_sessions(username)
    session.pop('session_token', None)
    return jsonify({'ok': True, 'message': 'Password changed. Please log in again with your new password.'})


@auth_bp.route('/users/<username>/profile', methods=['PUT'])
@admin_required
def update_user_profile(username):
    data = request.get_json() or {}
    display_name = data.get('display_name')
    email = data.get('email')
    success, message = user_manager.update_user_profile(username, display_name, email)
    if not success:
        return jsonify({'ok': False, 'error': message}), 400
    return jsonify({'ok': True, 'message': message})


@auth_bp.route('/users/<username>/password', methods=['PUT'])
@admin_required
def reset_user_password(username):
    data = request.get_json() or {}
    new_password = data.get('password', '')
    if not new_password:
        return jsonify({'ok': False, 'error': 'Password required'}), 400
    pw_err = _validate_password(new_password)
    if pw_err:
        return jsonify({'ok': False, 'error': pw_err}), 400
    success, message = user_manager.reset_user_password(username, new_password)
    if not success:
        return jsonify({'ok': False, 'error': message}), 400
    return jsonify({'ok': True, 'message': message})


@auth_bp.route('/users/<username>/password', methods=['GET'])
@login_required
def get_user_password(username):
    """Gone. Passwords are stored as hashes, so there is nothing to reveal.

    The route is kept so an old cached frontend gets a clear answer instead of
    a 404 that looks like a routing bug. To use someone's account for testing,
    reset their password through PUT /users/<username>/password.
    """
    return jsonify({'ok': False,
                    'error': 'Passwords are stored hashed and can no longer be read.',
                    'code': 'PASSWORD_REVEAL_REMOVED'}), 410


@auth_bp.route('/me/settings', methods=['GET', 'PATCH'])
@login_required
def contact_settings():
    from .market_db import get_contact_settings, update_contact_settings
    username = request.current_user['username']
    if request.method == 'PATCH':
        try:
            settings = update_contact_settings(username, request.get_json(silent=True))
        except ValueError as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400
    else:
        settings = get_contact_settings(username)
    return jsonify({'ok': True, **settings})


@auth_bp.route('/users/<username>/public', methods=['GET'])
@login_optional
def get_user_public(username):
    """Return public identity and only contact details this viewer may read."""
    from Backend.Controller.market_db import db_get_user
    from Backend.Controller import xp_db, pet_db
    u = db_get_user(username)
    if not u:
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    if u.get('role') == 'deleted':
        return jsonify({'ok': False, 'code': 'USER_DELETED', 'error': 'This account was deleted'}), 404
    from Backend.Service.visibility import exclude_for
    viewer = request.current_user
    exclusions = exclude_for(viewer['username'] if viewer else None)
    if username in exclusions.hidden.get('user', set()):
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    out = {
        'username':     u['username'],
        'display_name': u['display_name'],
        'avatar_url':   u['avatar_url'],
        'created_at':   u['created_at'],
        'bio':          u.get('bio', '') or '',
        **xp_db.public_summary(username, u.get('created_at')),
    }
    # The sign is public; the birthday and gender behind it never are.
    from Backend.Service.zodiac import zodiac_for
    zodiac = zodiac_for(u.get('birthday'))
    if zodiac and u.get('zodiac_visible', True):
        out['zodiac'] = zodiac
    # The cat, if there is one. Absent key when there is none. While the pet
    # section is in closed beta (see pet_controller.PET_CLOSED_BETA) the field
    # is only surfaced to the owner; other members must not even learn that a
    # cat exists.
    from Backend.Controller.pet_controller import PET_CLOSED_BETA
    viewer = request.current_user
    from .market_db import has_contact_access, CONTACT_FIELDS
    if has_contact_access(viewer['username'] if viewer else None, username):
        out['contact'] = {key: u.get(key, '') or '' for key in CONTACT_FIELDS}
    if not PET_CLOSED_BETA or (viewer and viewer.get('role') == 'horizon'):
        pet = pet_db.public_card(username, viewer['username'] if viewer else None)
        if pet:
            out['pet'] = pet
    return jsonify({'ok': True, 'user': out})


@auth_bp.route('/users/<username>/reviews', methods=['GET'])
@login_optional
def get_user_reviews(username):
    """Reviews (visible or blind-held) left on a user, with avg + count.

    Public-safe: a guest viewing /u/<username> needs the star count and the
    visible reviews to render the header. Writing still goes through
    /api/market/deals/<id>/review and that stays login-gated."""
    from Backend.Controller import market_db, xp_db
    from Backend.Service.visibility import exclude_for
    viewer = request.current_user
    exclusions = exclude_for(viewer['username'] if viewer else None)
    hidden_users = exclusions.hidden.get('user', set())
    if (username in exclusions.users or username in hidden_users
            or not market_db.db_get_user(username)):
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    data = market_db.get_reviews_for_user(username)
    data['reviews'] = [rev for rev in data['reviews']
                       if rev['from_user'] not in exclusions.users
                       and rev['from_user'] not in hidden_users
                       and str(rev['id']) not in exclusions.hidden.get('review', set())]
    ratings = [rev['rating'] for rev in data['reviews'] if not rev.get('hidden')]
    data['count'] = len(ratings)
    data['avg'] = round(sum(ratings) / len(ratings), 2) if ratings else None
    # Lazy settlement: pay XP for any review that became visible since last
    # submit (e.g. the blind window expired). award_review_xp is idempotent.
    for rev in data['reviews']:
        if not rev.get('hidden'):
            xp_db.award_review_xp(username, rev['rating'], rev['deal_id'])
    return jsonify({'ok': True, **data})


@auth_bp.route('/users/<username>/wall', methods=['GET'])
@login_optional
def get_user_wall(username):
    """Profile wall feed, newest first, paginated."""
    from Backend.Controller import market_db
    from Backend.Service.visibility import exclude_for
    viewer = request.current_user
    exclusions = exclude_for(viewer['username'] if viewer else None)
    hidden_users = exclusions.hidden.get('user', set())
    if (username in exclusions.users or username in hidden_users
            or not market_db.db_get_user(username)):
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    try:
        limit  = int(request.args.get('limit', 20))
        offset = int(request.args.get('offset', 0))
    except (TypeError, ValueError):
        limit, offset = 20, 0
    posts = market_db.list_wall_posts(username, limit=limit, offset=offset, exclusion=exclusions)
    return jsonify({'ok': True, 'posts': posts})


@auth_bp.route('/users/<username>/wall', methods=['POST'])
@login_required
def post_user_wall(username):
    """Write to someone's wall. Up to 5 posts per author per day; no self;
    reject >2 URLs; max 200 chars.
    """
    from Backend.Controller import market_db
    from Backend.Service.visibility import exclude_for
    from Backend.Service.content_filter import check
    me = request.current_user['username']
    if username in exclude_for(me).users:
        return jsonify({'ok': False, 'error': 'User blocked', 'code': 'BLOCKED'}), 403
    if me == username:
        return jsonify({'ok': False, 'error': "不能在自己的留言墙留言。"}), 400
    if not market_db.db_get_user(username):
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    body = request.get_json(silent=True) or {}
    content = (body.get('content') or '').strip()
    if not content:
        return jsonify({'ok': False, 'error': '内容不能为空。'}), 400
    if len(content) > market_db.WALL_MAX_LEN:
        return jsonify({'ok': False, 'error': f'最多 {market_db.WALL_MAX_LEN} 个字。'}), 400
    if len(market_db._URL_RE.findall(content)) > 2:
        return jsonify({'ok': False, 'error': '不能一次贴超过两个链接。'}), 400
    if check(content):
        return jsonify({'ok': False, 'error': 'Content blocked', 'code': 'CONTENT_BLOCKED'}), 422
    if market_db.count_wall_posts_today(me) >= market_db.WALL_DAILY_LIMIT:
        return jsonify({'ok': False, 'error': '今天留言次数已用完。'}), 429
    post = market_db.create_wall_post(username, me, content)
    from Backend.Controller import xp_db
    xp_db.award(me, 'wall', post['id'])
    return jsonify({'ok': True, 'post': post}), 201


@auth_bp.route('/users/<username>/wall/<post_id>', methods=['DELETE'])
@login_required
def delete_user_wall(username, post_id):
    from Backend.Controller import market_db
    me = request.current_user['username']
    is_admin = user_manager.check_permission(me, 'admin')
    ok = market_db.delete_wall_post(username, post_id, me, is_admin=is_admin)
    if not ok:
        return jsonify({'ok': False, 'error': 'Not found or not allowed'}), 404
    return jsonify({'ok': True})


# One attempt per person every 10 seconds, per worker: a wrong password here
# is a password guess like any other.
_DELETE_THROTTLE_SECONDS = 10
_delete_attempts = {}


@auth_bp.route('/account', methods=['DELETE'])
@login_required
def delete_own_account():
    """A member deletes their own account. Body `{password}`. Immediate and
    final (D1): see Backend/Service/account_purge.py for what goes and stays."""
    import time
    from Backend.Service.account_purge import purge_user
    username = request.current_user['username']
    if username == 'horizon':
        return jsonify({'ok': False, 'code': 'ROOT_ACCOUNT', 'error': 'This account cannot be deleted'}), 403
    now = time.time()
    if now - _delete_attempts.get(username, 0) < _DELETE_THROTTLE_SECONDS:
        return jsonify({'ok': False, 'code': 'TOO_MANY', 'error': 'Wait a moment and try again'}), 429
    _delete_attempts[username] = now
    body = request.get_json(silent=True)
    password = body.get('password') if isinstance(body, dict) else None
    if not isinstance(password, str) or not password:
        return jsonify({'ok': False, 'code': 'INVALID_PASSWORD', 'error': 'Password is incorrect'}), 401
    ok, _ = user_manager.authenticate_user(username, password)
    if not ok:
        return jsonify({'ok': False, 'code': 'INVALID_PASSWORD', 'error': 'Password is incorrect'}), 401
    report = purge_user(username)
    if not report['ok']:
        return jsonify({'ok': False, 'code': report.get('code', 'DELETE_FAILED'),
                        'error': 'Could not delete the account'}), 400
    _delete_attempts.pop(username, None)
    session.clear()
    return jsonify({'ok': True, 'purged': {'deleted': report['deleted'],
                                           'transferred': len(report['transferred'])}})


@auth_bp.route('/users/<username>', methods=['DELETE'])
@admin_required
def delete_user(username):
    success, message = user_manager.delete_user(username)
    if not success:
        return jsonify({'ok': False, 'error': message}), 400
    return jsonify({'ok': True, 'message': message})


@auth_bp.route('/permissions/check', methods=['POST'])
@login_required
def check_permissions():
    """检查用户权限"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'ok': False, 'error': 'Invalid JSON data'}), 400

        user_info = request.current_user
        username = user_info['username']

        permission = data.get('permission')
        sector = data.get('sector')

        result = {}

        if permission:
            result['has_permission'] = user_manager.check_permission(username, permission)

        if sector:
            result['has_sector_access'] = user_manager.check_sector_access(username, sector)

        return jsonify({
            'ok': True,
            'permissions': result
        })

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Permission check failed: {str(e)}'}), 500


@auth_bp.route('/db-info', methods=['GET'])
@admin_required
def db_info():
    """Return list of database files and their sizes."""
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_dir = os.path.join(base_dir, '_data')

        files = []
        if os.path.isdir(data_dir):
            for fname in sorted(os.listdir(data_dir)):
                if fname.endswith('.db') or fname.endswith('.sqlite'):
                    fpath = os.path.join(data_dir, fname)
                    if os.path.isfile(fpath):
                        files.append({
                            'name': fname,
                            'size': os.path.getsize(fpath),
                        })

        return jsonify({'ok': True, 'files': files})

    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


@auth_bp.route('/download-db', methods=['GET'])
@admin_required
def download_db():
    """Download all database files as a zip archive (horizon only).

    A full database dump is the widest read there is, so an ordinary admin is
    not enough: only the root horizon role. The frontend hides the button for
    everyone else, but this check is the one that matters.
    """
    viewer = request.current_user or {}
    if viewer.get('role') != 'horizon':
        return jsonify({'ok': False, 'error': 'Horizon role required',
                        'code': 'HORIZON_REQUIRED'}), 403
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_dir = os.path.join(base_dir, '_data')

        if not os.path.isdir(data_dir):
            return jsonify({'ok': False, 'error': 'Database directory not found'}), 500

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fname in os.listdir(data_dir):
                if fname.endswith('.db') or fname.endswith('.sqlite'):
                    fpath = os.path.join(data_dir, fname)
                    if os.path.isfile(fpath):
                        zf.write(fpath, arcname=fname)

        buf.seek(0)
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        return send_file(
            buf,
            mimetype='application/zip',
            as_attachment=True,
            download_name=f'horisation-db-{timestamp}.zip'
        )

    except Exception as e:
        return jsonify({'ok': False, 'error': f'Export failed: {str(e)}'}), 500