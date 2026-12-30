# Backend/Controller/user_manager.py
"""
用户管理系统
处理用户认证、权限管理、会话管理
数据存储：SQLite via market_db
"""

import os
import secrets
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from werkzeug.security import check_password_hash, generate_password_hash

from . import market_db
from Backend.Service.zodiac import zodiac_for
from Backend.Service import username as username_rules


class UserManager:
    """用户管理类"""

    # Prefixes written by werkzeug.security.generate_password_hash. Anything
    # that does not start with one of these is a legacy plaintext row from
    # before hashing, and is migrated on the owner's next successful login.
    # These live on the class, not at module level, because tests load this
    # file by AST and keep only imports and class definitions.
    HASH_PREFIXES = ('scrypt:', 'pbkdf2:')

    @staticmethod
    def is_password_hashed(stored) -> bool:
        """True when `stored` is a werkzeug password hash rather than plaintext."""
        return isinstance(stored, str) and stored.startswith(UserManager.HASH_PREFIXES)

    @staticmethod
    def hash_password(password: str) -> str:
        """Hash a password for storage. scrypt output is ~162 chars, which fits
        the existing User.password String(255) column, so no schema change is
        needed."""
        return generate_password_hash(password)

    # 用户权限等级定义 (Horizon > Admin > SVIP > VIP > USER)
    USER_ROLES = {
        'horizon': {
            'level': 100,
            'name': 'Horizon超级管理员',
            'sectors': ['all'],
            'permissions': ['admin', 'read', 'write', 'delete', 'user_manage']
        },
        'admin': {
            'level': 90,
            'name': '管理员',
            'sectors': ['horizon', 'admin'],
            'permissions': ['admin', 'read', 'write', 'delete']
        },
        'svip': {
            'level': 70,
            'name': 'SVIP用户',
            'sectors': ['vip', 'general'],
            'permissions': ['read', 'write']
        },
        'vip': {
            'level': 60,
            'name': 'VIP用户',
            'sectors': ['vip', 'general'],
            'permissions': ['read', 'write']
        },
        'user': {
            'level': 10,
            'name': '普通用户',
            'sectors': ['general'],
            'permissions': ['read']
        },
        # A deleted account's tombstone (Backend/Service/account_purge.py):
        # no permission at all, cannot sign in, the username stays taken.
        'deleted': {
            'level': 0,
            'name': '已注销用户',
            'sectors': [],
            'permissions': []
        }
    }

    def __init__(self, data_dir: str = "_data"):
        try:
            ttl_days = int(os.environ.get('SESSION_TTL_DAYS', '30'))
            if ttl_days <= 0:
                raise ValueError
            self.session_ttl = timedelta(days=ttl_days)
        except (ValueError, OverflowError) as exc:
            raise ValueError('SESSION_TTL_DAYS must be a positive integer within timedelta range') from exc
        self.data_dir  = data_dir
        self.notes_dir = os.path.join(data_dir, "notes")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(self.notes_dir, exist_ok=True)
        self._ensure_default_users()

    def _ensure_default_users(self):
        """Ensure default admin users exist in DB."""
        if not market_db.db_get_user('horizon'):
            market_db.db_create_user(
                'horizon', self.hash_password('horizon'), 'horizon',
                'horizon@horisation.com', 'Horizon Administrator'
            )
            print("✅ Created admin user: horizon")
        if not market_db.db_get_user('fanfan0315'):
            market_db.db_create_user(
                'fanfan0315', self.hash_password('yyf'), 'vip',
                'fanfan0315@horisation.com', 'Fanfan0315'
            )
            print("✅ Created user: fanfan0315")

    # ── Compatibility shims (used by friends_controller.py) ───────────────────

    def _load_users(self) -> Dict:
        """Compatibility shim — returns {username: user_dict} from DB."""
        users = market_db.db_list_users()
        return {u['username']: u for u in users}

    def _find_user(self, users: Dict, username: str) -> Tuple[Optional[str], Optional[Dict]]:
        """Find user by username field. Returns (key, user_dict)."""
        for key, user in users.items():
            if user.get('username') == username:
                return key, user
        return None, None

    # ── Auth ──────────────────────────────────────────────────────────────────

    def create_user(self, username: str, password: str, role: str,
                    email: str = "", display_name: str = "") -> Tuple[bool, str]:
        """(ok, English message). Callers that answer a browser use
        create_user_coded and send the code instead."""
        ok, code, params = self.create_user_coded(username, password, role,
                                                  email, display_name)
        if ok:
            return True, f"User {username} created successfully"
        return False, username_rules.message_for(code, params)

    def create_user_coded(self, username: str, password: str, role: str,
                          email: str = "", display_name: str = ""
                          ) -> Tuple[bool, Optional[str], dict]:
        """The one way a new account is made: (ok, code, params).

        Checks the username rule (new accounts only; see
        Backend/Service/username.py), then creates the row unless the name is
        taken in any letter case. Two simultaneous registrations of one name
        end with one account and one USERNAME_TAKEN, never an exception.
        """
        if not isinstance(role, str) or role not in self.USER_ROLES:
            return False, 'INVALID_ROLE', {}
        problem = username_rules.username_problem(username)
        if problem:
            return False, problem[0], problem[1]
        created = market_db.db_create_user_if_free(
            username, self.hash_password(password), role,
            email, display_name or username)
        if not created:
            return False, 'USERNAME_TAKEN', {}
        return True, None, {}

    def username_taken(self, username: str) -> bool:
        """True when a new account could not take this name (any letter case)."""
        return bool(market_db.db_usernames_ci(username))

    def _user_for_login(self, username: str) -> Optional[Dict]:
        """The account a typed sign-in name means.

        The exact spelling wins. Only when nothing matches exactly is the
        letter case ignored, and then only if exactly one account matches:
        older accounts may differ by case alone, and guessing between them
        would let one person's password be tried against another's account.
        """
        u = market_db.db_get_user(username)
        if u:
            return u
        matches = market_db.db_usernames_ci(username)
        if len(matches) == 1:
            return market_db.db_get_user(matches[0])
        return None

    def authenticate_user(self, username: str, password: str) -> Tuple[bool, Optional[Dict]]:
        """On success the returned dict carries the STORED username, which may
        differ in letter case from what was typed. Callers must use it."""
        u = self._user_for_login(username)
        if not u:
            return False, None
        if not u.get('is_active', True):
            return False, None
        stored = u.get('password') or ''
        if self.is_password_hashed(stored):
            if check_password_hash(stored, password):
                return True, self._self_user_dict(u)
            return False, None
        # Legacy plaintext row: accept the match once, then replace the stored
        # value with a hash so the plaintext never survives a second login.
        # Compared as bytes: compare_digest rejects non-ASCII str, and a legacy
        # password is allowed to contain anything the user typed.
        if stored and secrets.compare_digest(stored.encode('utf-8'),
                                             (password or '').encode('utf-8')):
            market_db.db_update_user(u['username'], password=self.hash_password(password))
            return True, self._self_user_dict(u)
        return False, None

    @staticmethod
    def is_suspended(user: dict, now: Optional[datetime] = None) -> bool:
        suspended_until = user.get('suspended_until')
        if not suspended_until:
            return False
        if isinstance(suspended_until, str):
            suspended_until = datetime.fromisoformat(suspended_until)
        return suspended_until.replace(tzinfo=None) > (now or datetime.utcnow())

    def create_session(self, username: str) -> str:
        token = secrets.token_urlsafe(32)
        market_db.db_cleanup_sessions()
        expires_at = datetime.utcnow() + self.session_ttl
        market_db.db_create_session(token, username, expires_at)
        return token

    def validate_session(self, session_token: str) -> Optional[Dict]:
        sess = market_db.db_get_session(session_token)
        if not sess:
            return None
        expires_at = sess['expires_at']
        if isinstance(expires_at, str):
            expires_at = datetime.fromisoformat(expires_at)
        # Compare as naive UTC datetimes
        if expires_at.tzinfo is not None:
            expires_at = expires_at.replace(tzinfo=None)
        now = datetime.utcnow()
        if now >= expires_at:
            market_db.db_delete_session(session_token)
            return None
        u = market_db.db_get_user(sess['username'])
        if u:
            if not u['is_active']:
                market_db.db_delete_session(session_token)
                return None
            if self.is_suspended(u, now):
                return None
            renew_before = now + self.session_ttl - timedelta(days=1)
            if expires_at < renew_before:
                market_db.db_renew_session(session_token, now + self.session_ttl, renew_before)
            return self._self_user_dict(u)
        return None

    def logout_user(self, session_token: str) -> bool:
        sess = market_db.db_get_session(session_token)
        if not sess:
            return False
        market_db.db_delete_session(session_token)
        return True

    def check_permission(self, username: str, permission: str) -> bool:
        u = market_db.db_get_user(username)
        if not u:
            return False
        role = u.get('role', '')
        if role not in self.USER_ROLES:
            return False
        return permission in self.USER_ROLES[role]['permissions']

    def check_sector_access(self, username: str, sector: str) -> bool:
        u = market_db.db_get_user(username)
        if not u:
            return False
        role = u.get('role', '')
        if role not in self.USER_ROLES:
            return False
        role_sectors = self.USER_ROLES[role]['sectors']
        if 'all' in role_sectors:
            return True
        return sector in role_sectors

    def get_user_info(self, username: str) -> Optional[Dict]:
        u = market_db.db_get_user(username)
        if not u:
            return None
        return {
            'username':     u['username'],
            'role':         u['role'],
            'display_name': u['display_name'],
            'email':        u['email'],
            'created_at':   u['created_at'],
            'is_active':    u['is_active'],
            'fx_qualified': bool(u.get('fx_qualified', False)),
            'role_info':    self.USER_ROLES.get(u['role'], {}),
        }

    def list_users(self) -> List[Dict]:
        return [{
            'username':     u['username'],
            'role':         u['role'],
            'display_name': u['display_name'],
            'email':        u['email'],
            'created_at':   u['created_at'],
            'is_active':    u['is_active'],
            'fx_qualified': bool(u.get('fx_qualified', False)),
            'role_info':    self.USER_ROLES.get(u['role'], {}),
        } for u in market_db.db_list_users()]

    def search_users(self, query: str) -> List[Dict]:
        return market_db.db_search_users(query)

    def update_user_role(self, username: str, new_role: str) -> Tuple[bool, str]:
        if new_role not in self.USER_ROLES:
            return False, f"Invalid role: {new_role}"
        if not market_db.db_update_user(username, role=new_role):
            return False, "User not found"
        return True, f"User {username} role updated to {new_role}"

    def update_user_fx(self, username: str, qualified: bool) -> Tuple[bool, str]:
        if not market_db.db_update_user(username, fx_qualified=bool(qualified)):
            return False, "User not found"
        return True, f"User {username} fx_qualified set to {bool(qualified)}"

    def deactivate_user(self, username: str) -> Tuple[bool, str]:
        if not market_db.db_update_user(username, is_active=False):
            return False, "User not found"
        market_db.db_delete_user_sessions(username)
        return True, f"User {username} deactivated"

    def activate_user(self, username: str) -> Tuple[bool, str]:
        if not market_db.db_update_user(username, is_active=True):
            return False, "User not found"
        return True, f"User {username} activated"

    def update_user_profile(self, username: str, display_name: str = None,
                            email: str = None, avatar_url: str = None,
                            contact_info: str = None,
                            contact_hidden: bool = None,
                            wechat: str = None,
                            phone: str = None,
                            address: str = None,
                            postal_code: str = None,
                            bio: str = None,
                            gender: str = None,
                            birthday=None,
                            zodiac_visible: bool = None) -> Tuple[bool, str]:
        """None means "leave as is" for every field. `birthday` takes a
        `date`, or '' to clear it; the controller has already validated."""
        fields = {}
        if display_name is not None:
            fields['display_name'] = display_name
        if email is not None:
            fields['email'] = email
        if avatar_url is not None:
            fields['avatar_url'] = avatar_url
        if contact_info is not None:
            fields['contact_info'] = contact_info
        if contact_hidden is not None:
            fields['contact_hidden'] = bool(contact_hidden)
        if wechat is not None:
            fields['wechat'] = wechat
        if phone is not None:
            fields['phone'] = phone
        if address is not None:
            fields['address'] = address
        if postal_code is not None:
            fields['postal_code'] = postal_code
        if bio is not None:
            fields['bio'] = bio
        if gender is not None:
            fields['gender'] = gender
        if birthday is not None:
            fields['birthday'] = birthday or None
        if zodiac_visible is not None:
            fields['zodiac_visible'] = bool(zodiac_visible)
        if not market_db.db_update_user(username, **fields):
            return False, "User not found"
        return True, f"User {username} profile updated"

    def reset_user_password(self, username: str, new_password: str) -> Tuple[bool, str]:
        if len(new_password) < 6:
            return False, "Password must be at least 6 characters"
        if not market_db.db_update_user(username, password=self.hash_password(new_password)):
            return False, "User not found"
        market_db.db_delete_user_sessions(username)
        return True, f"Password for {username} has been reset"

    def delete_user(self, username: str) -> Tuple[bool, str]:
        """Admin delete. Same path as a member deleting their own account:
        the data is purged and the row stays as a tombstone, so nothing is
        left pointing at a user that no longer exists."""
        from Backend.Service.account_purge import purge_user
        report = purge_user(username)
        if report['ok']:
            return True, f"User {username} deleted"
        return False, {
            'ROOT_ACCOUNT': "Cannot delete the root admin account",
            'ALREADY_DELETED': "User is already deleted",
        }.get(report.get('code'), "User not found")

    def _public_user_dict(self, u: dict) -> dict:
        return {
            'username':     u['username'],
            'role':         u['role'],
            'display_name': u.get('display_name', u['username']),
            'email':        u.get('email', ''),
            'avatar_url':   u.get('avatar_url'),
            'fx_qualified': bool(u.get('fx_qualified', False)),
            'bio':          u.get('bio', '') or '',
            'role_info':    self.USER_ROLES.get(u['role'], {}),
        }

    def _self_user_dict(self, u: dict) -> dict:
        """Full profile view returned to the logged-in user themselves
        (login + check-session). Includes contact fields so the Profile
        page can re-display phone / wechat / address / postal_code after save."""
        d = self._public_user_dict(u)
        d['lang'] = u.get('lang', '')
        d['contact_visibility'] = u.get('contact_visibility') or 'private'
        d['address2'] = u.get('address2') or ''
        d['contact_hidden'] = bool(u.get('contact_hidden', False))
        d['contact_info']   = u.get('contact_info', '') or ''
        d['wechat']         = u.get('wechat', '') or ''
        d['phone']          = u.get('phone', '') or ''
        d['address']        = u.get('address', '') or ''
        d['postal_code']    = u.get('postal_code', '') or ''
        # Gender and the exact birthday are for the owner only; everyone
        # else gets at most the zodiac sign (see auth_controller.get_user_public).
        d['gender']         = u.get('gender', '') or ''
        d['birthday']       = u.get('birthday', '') or ''
        d['zodiac']         = zodiac_for(d['birthday'])
        d['zodiac_visible'] = bool(u.get('zodiac_visible', True))
        # Terms and the AI notice (Doc/ios decisions D4, D5). `needs_terms`
        # puts the consent gate in front of the app; `ai_consent` is what the
        # AI routes check.
        d['needs_terms']    = not u.get('terms_accepted', False)
        d['ai_consent']     = bool(u.get('ai_consent', False))
        return d


# 创建全局用户管理器实例
user_manager = UserManager()
