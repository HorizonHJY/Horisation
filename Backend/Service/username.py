"""The username rule for NEW accounts, in one place.

A username is the account id: unique, typed at sign-in, part of /u/<username>.
The display name is the free one (Chinese, duplicates, anything).

Both ways of making an account (invite signup and the admin's Create user) go
through `user_manager.create_user_coded`, which calls `username_problem`.
Accounts that already exist are never checked against this: an older Chinese
or punctuated username keeps working and still signs in.

No Flask, no DB. Table-driven tests in tests/test_username_rules.py.
The browser mirrors the rule in frontend/src/lib/username.js for instant
feedback; this file is the one that decides.
"""

import re
from typing import Optional, Tuple

USERNAME_MIN = 3
USERNAME_MAX = 20

# Spelled out on purpose: \w and str.isalnum() also accept Chinese and
# full-width letters.
_ALLOWED = re.compile(r'[A-Za-z0-9_]+')

_UPPER_TO_LOWER = {c: c + 32 for c in range(ord('A'), ord('Z') + 1)}

# The English sentence older clients show; the page translates `code`.
MESSAGES = {
    'USERNAME_REQUIRED': 'Username is required',
    'USERNAME_TOO_SHORT': 'Username must be at least {min} characters',
    'USERNAME_TOO_LONG': 'Username must be at most {max} characters',
    'USERNAME_INVALID_CHARS': 'Username can only use English letters, numbers and underscore',
    'USERNAME_TAKEN': 'Username already exists',
}


def ascii_lower(name: str) -> str:
    """Fold A-Z only, which is exactly what SQLite's lower() does.

    str.lower() also folds non-ASCII letters; using it on one side of a
    comparison and SQLite on the other would disagree about older usernames.
    """
    return (name or '').translate(_UPPER_TO_LOWER)


def username_problem(name) -> Optional[Tuple[str, dict]]:
    """None when `name` may be registered, else (code, params)."""
    if not isinstance(name, str) or not name:
        return 'USERNAME_REQUIRED', {}
    if not _ALLOWED.fullmatch(name):
        return 'USERNAME_INVALID_CHARS', {}
    if len(name) < USERNAME_MIN:
        return 'USERNAME_TOO_SHORT', {'min': USERNAME_MIN}
    if len(name) > USERNAME_MAX:
        return 'USERNAME_TOO_LONG', {'max': USERNAME_MAX}
    return None


def message_for(code: str, params: Optional[dict] = None) -> str:
    return MESSAGES.get(code, code).format(**(params or {}))
