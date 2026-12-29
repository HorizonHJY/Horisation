"""The two accounts an App Store reviewer signs in with, and something for
them to look at (Doc/ios plan 3.7, decision D6).

    python scripts/seed_review_account.py                 # create what is missing
    python scripts/seed_review_account.py --no-photos     # the same, without R2
    python scripts/seed_review_account.py --reset-password
    python scripts/seed_review_account.py --deactivate    # after the review
    python scripts/seed_review_account.py --activate      # before the next one

Run it on the server, in the project folder, with the site's Python. It can
be run any number of times: an account, listing, post or message that is
already there is left alone, so nothing is doubled.

What it makes: `appreview` and `appreview2` (role `user`, Terms and the AI
notice already agreed, so no dialog stands in the reviewer's way), the invite
code `APPREVIEW` for one year, one listing each with a photo, one board
message each, a friendship with six chat lines between them, and one wall
post. Nothing else on the site is touched.

The password is never written in this file. A new account gets the value of
REVIEW_PASSWORD (the site's password rule applies), or a random one, which is
printed once: copy it into App Store Connect. An account that already exists
keeps its password unless --reset-password is given.
"""

import argparse
import os
import secrets
import string
import sys
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Backend.Controller import market_db  # noqa: E402
from Backend.Controller.user_manager import user_manager  # noqa: E402

ACCOUNTS = [
    {'username': 'appreview', 'display_name': 'Alex (App Review)'},
    {'username': 'appreview2', 'display_name': 'Jamie (App Review)'},
]
INVITE_CODE = 'APPREVIEW'
INVITED_BY = 'horizon'

# The photos are pictures the site already ships.
LISTINGS = [
    {'seller': 'appreview', 'title': 'Gomoku set, wooden board', 'price': 18.0, 'original_price': 35.0,
     'category': 'other', 'condition': 'used_6m', 'photo': 'frontend/public/fun/gomoku.webp',
     'description': 'Full set of stones, board in good shape. Pickup near campus.'},
    {'seller': 'appreview2', 'title': 'Poker chip set, 300 pieces', 'price': 25.0, 'original_price': 40.0,
     'category': 'other', 'condition': 'used_1y', 'photo': 'frontend/public/fun/poker.webp',
     'description': 'Chips, two decks and a dealer button in the case. Used a handful of times.'},
]
BOARD = [
    ('appreview', 'Just moved in for the spring term. Any recommendations for a good noodle place nearby?'),
    ('appreview2', 'Selling a few things before I move out in May. Message me if you need a desk lamp.'),
]
CHAT = [
    ('appreview', 'Hi Jamie, is the poker chip set still available?'),
    ('appreview2', 'Hi Alex, yes it is.'),
    ('appreview', 'Great. Could you do $22?'),
    ('appreview2', 'Sure, $22 works.'),
    ('appreview', 'Thanks. Saturday afternoon at the library entrance?'),
    ('appreview2', 'Saturday at 2 works for me. See you there.'),
]
WALL = {'profile': 'appreview', 'author': 'appreview2', 'content': 'Friendly and on time. Thanks for the smooth pickup!'}


def new_password() -> str:
    """Random, and always inside the site's rule (upper, lower, digit, 8+)."""
    alphabet = string.ascii_letters + string.digits
    return 'Rv' + secrets.choice(string.digits) + ''.join(secrets.choice(alphabet) for _ in range(17))


def password_problem(password: str):
    from Backend.Controller.auth_controller import _validate_password
    return _validate_password(password)


def _room(a: str, b: str) -> str:
    return ':'.join(sorted([a, b]))


def _r2_upload(path: str):
    from Backend.Controller import r2_manager
    with open(path, 'rb') as handle:
        return r2_manager.upload_image(handle, os.path.basename(path))


def seed(password=None, reset_password=False, photos=True, upload=_r2_upload, root=ROOT) -> dict:
    """Create whatever is missing. Returns what was made and what was kept."""
    report = {'created': [], 'kept': [], 'warnings': [], 'password': None}
    made, kept = report['created'].append, report['kept'].append
    if password and password_problem(password):
        raise ValueError(password_problem(password))

    fresh = [a for a in ACCOUNTS if market_db.db_get_user(a['username']) is None]
    if fresh or reset_password:
        password = password or new_password()
        report['password'] = password
    for account in ACCOUNTS:
        name = account['username']
        if account in fresh:
            ok, code, _ = user_manager.create_user_coded(name, password, 'user', display_name=account['display_name'])
            if not ok:
                raise RuntimeError(f'could not create {name}: {code}')
            made(f'account {name}')
        else:
            kept(f'account {name}')
            if reset_password:
                market_db.db_update_user(name, password=user_manager.hash_password(password))
                made(f'new password for {name}')
        market_db.db_update_user(name, is_active=True)
        market_db.db_mark_consent(name, 'terms')
        market_db.db_mark_consent(name, 'ai')

    now = datetime.utcnow()
    if market_db.create_invite_code(INVITE_CODE, now - timedelta(days=1), now + timedelta(days=365), INVITED_BY):
        made(f'invite code {INVITE_CODE}')
    else:
        kept(f'invite code {INVITE_CODE}')

    for item in LISTINGS:
        mine = market_db.get_my_listings(item['seller'])
        if any(row.get('title') == item['title'] for row in mine):
            kept(f"listing {item['title']}")
            continue
        listing_id = market_db.create_listing(
            seller=item['seller'], title=item['title'], description=item['description'], price=item['price'],
            category=item['category'], contact='', original_price=item['original_price'],
            delivery_type='pickup', condition=item['condition'])
        made(f"listing {item['title']}")
        if not photos:
            continue
        try:
            r2_key, r2_url = upload(os.path.join(root, item['photo']))
            market_db.add_image(listing_id, r2_url, r2_key, 0)
        except Exception as exc:    # no R2 config, no network: the listing stays, without a photo
            report['warnings'].append(f"no photo on {item['title']}: {exc}")

    with market_db.Session() as s:
        posted = {(m.username, m.content) for m in s.query(market_db.Message).filter(
            market_db.Message.username.in_([a['username'] for a in ACCOUNTS]))}
        chatted = s.query(market_db.PrivateChatMessage).filter_by(room_key=_room('appreview', 'appreview2')).count()
    names = {a['username']: a['display_name'] for a in ACCOUNTS}
    for author, content in BOARD:
        if (author, content) in posted:
            kept(f'board message by {author}')
        else:
            market_db.post_message(author, names[author], content)
            made(f'board message by {author}')

    if market_db.are_friends('appreview', 'appreview2'):
        kept('friendship')
    else:
        request = market_db.send_friend_request('appreview', 'appreview2')
        if request is None:
            # A request is already waiting, in one direction or the other.
            with market_db.Session() as s:
                row = s.query(market_db.FriendRequest).filter(
                    market_db.FriendRequest.status == 'pending',
                    market_db.FriendRequest.from_user.in_(list(names)),
                    market_db.FriendRequest.to_user.in_(list(names))).first()
                request = {'id': row.id, 'to_user': row.to_user} if row else None
        if request is None or not market_db.respond_friend_request(request['id'], request.get('to_user', 'appreview2'), True):
            raise RuntimeError('could not make the two accounts friends')
        made('friendship')

    if chatted:
        kept('chat')
    else:
        for sender, content in CHAT:
            market_db.save_chat_message(_room('appreview', 'appreview2'), sender, content)
        made(f'chat ({len(CHAT)} lines)')

    wall = market_db.list_wall_posts(WALL['profile'], limit=50)
    if any(post.get('content') == WALL['content'] for post in wall):
        kept('wall post')
    else:
        market_db.create_wall_post(WALL['profile'], WALL['author'], WALL['content'])
        made('wall post')
    return report


def set_active(active: bool) -> list:
    """Switch both accounts on or off. Off also ends their sessions at the
    next request (validate_session refuses an inactive account)."""
    changed = []
    for account in ACCOUNTS:
        if market_db.db_update_user(account['username'], is_active=active):
            changed.append(account['username'])
    return changed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--deactivate', action='store_true', help='switch both accounts off')
    group.add_argument('--activate', action='store_true', help='switch both accounts back on')
    parser.add_argument('--reset-password', action='store_true', help='give both accounts a new password')
    parser.add_argument('--no-photos', action='store_true', help='do not upload listing photos to R2')
    args = parser.parse_args(argv)

    if args.deactivate or args.activate:
        changed = set_active(args.activate)
        print(('Switched on: ' if args.activate else 'Switched off: ') + (', '.join(changed) or 'no such accounts'))
        return 0 if changed else 1

    report = seed(password=os.environ.get('REVIEW_PASSWORD') or None,
                  reset_password=args.reset_password, photos=not args.no_photos)
    for line in report['created']:
        print('created  ', line)
    for line in report['kept']:
        print('kept     ', line)
    for line in report['warnings']:
        print('WARNING  ', line)
    if report['password']:
        print('\nPassword for both accounts (shown once, put it in App Store Connect):')
        print('  ' + report['password'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
