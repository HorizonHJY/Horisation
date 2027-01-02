"""A throw-away instance for the *-live checks: the real Flask app on the
built frontend, with test accounts in a fresh database.

  python frontend/tests/live-server.py ACCOUNTS.json [players] [port]

Writes {"username": "password", ...} to ACCOUNTS.json, then serves. It refuses
to start when _data/market.db already has accounts, so it cannot touch a
database somebody uses: run it in CI or in a separate checkout.
"""
import json
import os
import secrets
import sys
from itertools import cycle

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ['LOCAL_DEV'] = '1'
os.makedirs('_data', exist_ok=True)

from Backend.Controller import market_db as db  # noqa: E402

NAMES = ['Mochi', '阿月', 'Mia', '老周', 'Leo', '小满', 'Nina', '阿哲', 'Kira', '大橘']


def main(out, players=10, port=5411):
    db.init_db()
    with db.Session() as s:
        if s.query(db.User).count():
            sys.exit('_data/market.db already has accounts: not a throw-away database')
    accounts = {f'cat{i + 1}': secrets.token_urlsafe(9) for i in range(int(players))}
    for (name, password), shown in zip(accounts.items(), cycle(NAMES)):
        db.db_create_user(name, password, 'user', display_name=shown)
    from app import app, socketio
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(accounts, f)
    socketio.run(app, host='127.0.0.1', port=int(port), allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
