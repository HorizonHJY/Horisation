"""Read-only: how many existing usernames would not pass the rule for new
accounts, and how many differ from another only by letter case.

    python scripts/audit_usernames.py [path/to/market.db]     (default _data/market.db)

Prints counts only, never a username, so the output can be pasted into a PR.
Opens the database read-only (SQLite `mode=ro`); nothing is written. Existing
accounts are not renamed or blocked whatever this prints: the rule applies to
new registrations only (Backend/Service/username.py).
"""

import os
import sqlite3
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Service.username import ascii_lower, username_problem  # noqa: E402


def audit(db_path: str) -> dict:
    uri = 'file:' + os.path.abspath(db_path).replace('\\', '/') + '?mode=ro'
    con = sqlite3.connect(uri, uri=True)
    try:
        names = [row[0] for row in con.execute('SELECT username FROM user')]
    finally:
        con.close()
    reasons = Counter()
    for name in names:
        problem = username_problem(name)
        if problem:
            reasons[problem[0]] += 1
    groups = Counter(ascii_lower(name) for name in names)
    clashing = {key: n for key, n in groups.items() if n > 1}
    return {
        'accounts': len(names),
        'outside_new_rule': sum(reasons.values()),
        'by_reason': dict(sorted(reasons.items())),
        'case_only_duplicate_groups': len(clashing),
        'accounts_in_those_groups': sum(clashing.values()),
    }


if __name__ == '__main__':
    result = audit(sys.argv[1] if len(sys.argv) > 1 else os.path.join('_data', 'market.db'))
    for key, value in result.items():
        print(f'{key}: {value}')
