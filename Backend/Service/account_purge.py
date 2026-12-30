"""Deleting an account: what goes, what stays, in one place.

`purge_user(username)` is the only way an account is removed (the member's own
DELETE /api/auth/account and the admin's delete both call it). Decision D1,
Horizon 2026-12-16 (Doc/ios/decisions.md):

  * the `user` row stays as a tombstone: personal fields cleared,
    role 'deleted', the username reserved for good;
  * what the person owned or wrote for themselves is deleted (PURGE);
  * what other people's records depend on stays, and now resolves to the
    tombstone's name (KEEP): board messages, chats, reviews, deals.

No Flask. Every table of the site lives in the one SQLite file, so the whole
purge is one transaction: it either all happens or none of it does. Objects
in R2 and the notes file are removed after the commit, best effort; a failure
there is logged and reported, never raised.

**A new table with a username in it must be added to PURGE, KEEP or handled
in `_purge`**: tests/test_account_purge.py walks the schema and fails on a
table nobody classified.
"""
import logging
import os
from datetime import datetime

from sqlalchemy import text

from Backend.Controller import market_db

log = logging.getLogger(__name__)

ROOT = 'horizon'
TOMBSTONE_NAME = '已注销用户'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# table -> the columns that name the account. A row goes when any matches.
PURGE = {
    'session': ['username'],
    'web_push_subscription': ['username'],
    'user_seen_marks': ['username'],
    'chat_read': ['username'],
    'contact_visibility_users': ['owner_username', 'viewer_username'],
    'friend_requests': ['from_user', 'to_user'],
    'friendships': ['user_a', 'user_b'],
    'contact_requests': ['from_user', 'to_user'],
    'blocks': ['blocker', 'blocked'],
    'reports': ['reporter'],                 # reports ABOUT the account stay for the admins
    'group_members': ['username'],
    'group_join_requests': ['username'],
    'pets': ['username'],
    'pet_interactions': ['owner', 'actor'],
    'user_xp': ['username'],
    'xp_events': ['username'],
    'memos': ['username'],
    'memo_lists': ['username'],
    'birthdays': ['owner'],
    'mbti_results': ['username'],
    'tarot_readings': ['username'],
    'tarot_followups': ['username'],
    'tarot_daily': ['username'],
    'tarot_daily_followups': ['username'],
    'bazi_readings': ['username'],           # really deleted here, unlike the page's "hide" (D1)
    'bazi_followups': ['username'],
    'bazi_compat_readings': ['username'],
    'bazi_compat_followups': ['username'],
    'ai_reading_feedback': ['username'],
    'tod_draws': ['username'],
    'tod_ratings': ['username'],
    'uc_players': ['username'],
    'ct_players': ['username'],
    'game_presence': ['username'],
    'listing_clicks': ['username'],
    'listing_offers': ['seller', 'buyer'],
    'wanted_listings': ['buyer_username'],
    'tasks': ['poster_username'],
    'fx_posts': ['owner_username'],
    'bill_members': ['username'],
    'travel_plan_members': ['username'],
    'farm_coin_ledger': ['owner'],
    'farm_coins': ['owner'],
    'farm_crop_unlocks': ['owner'],
    'farm_items': ['owner'],
    'farm_log': ['owner', 'actor'],
    'farm_plots': ['owner'],
    'farm_purchases': ['owner'],
    'farm_steals': ['thief', 'owner'],
    'farm_warehouse': ['owner'],
}

# Rows that stay. The username in them now belongs to the tombstone, so every
# display lookup answers 已注销用户 with no picture. The value says why.
KEEP = {
    'messages': 'board posts stay readable; the cached display name is overwritten',
    'message_likes': 'a like count would change under other people',
    'profile_wall': 'posts on OTHER walls stay; the account\'s own wall is deleted',
    'private_chat_messages': 'the other person keeps their conversation',
    'group_messages': 'the group keeps its conversation',
    'reviews': 'the other party keeps their rating history',
    'deals': 'reviews hang off deals',
    'market_meetups': 'history of the other party; live ones are cancelled',
    'reports': 'reports about the account stay for the admins',
    'hidden_content': 'moderation record',
    'ai_usage': 'cost accounting; no content',
    'announcements': 'site content', 'polls': 'site content', 'poll_options': 'site content',
    'places': 'site content', 'invite_codes': 'site record', 'app_releases': 'site record',
    'game_rooms': 'short-lived rooms, cleaned by their own rules',
    'uc_rooms': 'short-lived rooms', 'ct_rooms': 'short-lived rooms',
    'bill_participants': 'the ledger line stays for the others, unlinked from the account',
    'bill_expenses': 'shared ledger', 'bill_settlements': 'shared ledger',
}

# No account in the row at all.
NO_ACCOUNT = {'categories', 'farm_daily_prices'}

# Handled by hand in _purge (ownership, cascades, R2 objects).
SPECIAL = {'user', 'listings', 'listing_images', 'rail_impressions', 'sublets', 'sublet_images',
           'groups', 'travel_plans', 'travel_entries', 'travel_guides', 'bill_splits',
           'poll_votes', 'poll_vote_extras'}


def _tables(conn):
    return {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))}


def _delete(conn, table, where, **params):
    return conn.execute(text(f'DELETE FROM "{table}" WHERE {where}'), params).rowcount or 0


def _purge(conn, u, report, r2_keys):
    have = _tables(conn)
    count = report['deleted']

    def drop(table, where, **params):
        if table in have:
            n = _delete(conn, table, where, **params)
            if n:
                count[table] = count.get(table, 0) + n

    def ids(sql, **params):
        return [r[0] for r in conn.execute(text(sql), params)]

    def keys(sql, **params):
        r2_keys.extend(k for k in ids(sql, **params) if k)

    # ── listings and housing posts, with their photos ────────────────────
    if 'listings' in have:
        mine = ids('SELECT id FROM listings WHERE seller_username = :u', u=u)
        for lid in mine:
            if 'listing_images' in have:
                keys('SELECT r2_key FROM listing_images WHERE listing_id = :i', i=lid)
            for table in ('listing_images', 'rail_impressions', 'listing_clicks', 'listing_offers'):
                drop(table, 'listing_id = :i', i=lid)
            drop('hidden_content', "target_type = 'listing' AND target_id = :i", i=lid)
        drop('listings', 'seller_username = :u', u=u)
        # Somebody else's listing held for this account goes back on sale.
        conn.execute(text("UPDATE listings SET status = 'active', reserved_for = NULL "
                          "WHERE reserved_for = :u AND status = 'reserved'"), {'u': u})
    if 'sublets' in have:
        for sid in ids('SELECT id FROM sublets WHERE owner_username = :u', u=u):
            if 'sublet_images' in have:
                keys('SELECT r2_key FROM sublet_images WHERE sublet_id = :i', i=sid)
            drop('sublet_images', 'sublet_id = :i', i=sid)
        drop('sublets', 'owner_username = :u', u=u)

    # ── meetups: the row is the other person's history; a live one ends ───
    if 'market_meetups' in have:
        conn.execute(text("UPDATE market_meetups SET status = 'cancelled' "
                          "WHERE (seller = :u OR buyer = :u) AND status IN ('pending', 'accepted')"), {'u': u})

    # ── groups: hand over, or close an empty one ─────────────────────────
    if 'groups' in have:
        for gid in ids('SELECT id FROM groups WHERE owner = :u', u=u):
            heir = conn.execute(text(
                'SELECT username FROM group_members WHERE group_id = :g AND username != :u '
                'ORDER BY joined_at, id LIMIT 1'), {'g': gid, 'u': u}).scalar()
            if heir:
                conn.execute(text('UPDATE groups SET owner = :h WHERE id = :g'), {'h': heir, 'g': gid})
                conn.execute(text("UPDATE group_members SET role = 'owner' WHERE group_id = :g AND username = :h"),
                             {'h': heir, 'g': gid})
                report['transferred'].append({'kind': 'group', 'id': gid, 'to': heir})
            else:
                keys('SELECT cover_key FROM groups WHERE id = :g', g=gid)
                for table in ('group_join_requests', 'group_members', 'group_messages'):
                    drop(table, 'group_id = :g', g=gid)
                drop('groups', 'id = :g', g=gid)

    # ── trips and bills: hand over to another member, else delete ────────
    def drop_bill(bid):
        for table in ('bill_participants', 'bill_expenses', 'bill_settlements', 'bill_members'):
            drop(table, 'bill_id = :b', b=bid)
        drop('bill_splits', 'id = :b', b=bid)

    if 'travel_guides' in have:                       # a published guide is public content of theirs
        keys('SELECT cover_key FROM travel_guides WHERE author = :u', u=u)
        drop('travel_guides', 'author = :u', u=u)
    trip_bills = set()
    if 'travel_plans' in have:
        for pid, bid in conn.execute(text('SELECT id, bill_id FROM travel_plans WHERE created_by = :u'), {'u': u}).all():
            heir = conn.execute(text(
                'SELECT username FROM travel_plan_members WHERE plan_id = :p AND username != :u '
                'ORDER BY added_at, id LIMIT 1'), {'p': pid, 'u': u}).scalar() if 'travel_plan_members' in have else None
            if bid:
                trip_bills.add(bid)
            if heir:
                conn.execute(text('UPDATE travel_plans SET created_by = :h WHERE id = :p'), {'h': heir, 'p': pid})
                if bid and 'bill_splits' in have:
                    conn.execute(text('UPDATE bill_splits SET created_by = :h WHERE id = :b'), {'h': heir, 'b': bid})
                report['transferred'].append({'kind': 'trip', 'id': pid, 'to': heir})
            else:
                if 'travel_guides' in have:
                    keys('SELECT cover_key FROM travel_guides WHERE plan_id = :p', p=pid)
                for table in ('travel_entries', 'travel_plan_members', 'travel_guides'):
                    drop(table, 'plan_id = :p', p=pid)
                drop('travel_plans', 'id = :p', p=pid)
                if bid:
                    drop_bill(bid)
    if 'bill_splits' in have:
        for bid in ids('SELECT id FROM bill_splits WHERE created_by = :u', u=u):
            if bid in trip_bills:
                continue
            heir = conn.execute(text(
                'SELECT username FROM bill_members WHERE bill_id = :b AND username != :u '
                'ORDER BY added_at, id LIMIT 1'), {'b': bid, 'u': u}).scalar() if 'bill_members' in have else None
            if heir:
                conn.execute(text('UPDATE bill_splits SET created_by = :h WHERE id = :b'), {'h': heir, 'b': bid})
                report['transferred'].append({'kind': 'bill', 'id': bid, 'to': heir})
            else:
                drop_bill(bid)
    # In a bill that lives on, the ledger line stays (the others' sums depend
    # on it) but no longer points at an account.
    if 'bill_participants' in have:
        conn.execute(text('UPDATE bill_participants SET username = NULL WHERE username = :u'), {'u': u})

    # ── polls: the ballot goes, with its extra choices ───────────────────
    if 'poll_votes' in have:
        for vid in ids('SELECT id FROM poll_votes WHERE username = :u', u=u):
            drop('poll_vote_extras', 'vote_id = :v', v=vid)
        drop('poll_votes', 'username = :u', u=u)

    # ── the account's own wall; its posts on other walls stay ────────────
    drop('profile_wall', 'profile_user = :u', u=u)

    # ── everything that is simply theirs ─────────────────────────────────
    for table, columns in PURGE.items():
        drop(table, ' OR '.join(f'"{c}" = :u' for c in columns), u=u)

    # ── loose ends in rows that stay ─────────────────────────────────────
    if 'tasks' in have:
        conn.execute(text("UPDATE tasks SET claimed_by = NULL WHERE claimed_by = :u"), {'u': u})
    if 'birthdays' in have:
        conn.execute(text('UPDATE birthdays SET linked_username = NULL WHERE linked_username = :u'), {'u': u})
    if 'messages' in have:
        conn.execute(text('UPDATE messages SET display_name = :n WHERE username = :u'),
                     {'n': TOMBSTONE_NAME, 'u': u})

    # ── the tombstone ────────────────────────────────────────────────────
    avatar = conn.execute(text('SELECT avatar_url FROM user WHERE username = :u'), {'u': u}).scalar() or ''
    marker = '/avatars/'
    if marker in avatar:                              # an uploaded picture, not a built-in preset
        tail = avatar.split(marker, 1)[1].split('?', 1)[0]
        if tail.startswith(u + '.'):
            r2_keys.append('avatars/' + tail)
    conn.execute(text(
        "UPDATE user SET role = 'deleted', is_active = 0, deleted_at = :now, password = '', "
        "display_name = :name, email = '', lang = '', avatar_url = NULL, contact_info = '', "
        "contact_hidden = 1, contact_visibility = 'private', address2 = '', wechat = '', phone = '', "
        "address = '', postal_code = '', fx_qualified = 0, bio = '', gender = '', birthday = NULL, "
        "zodiac_visible = 0, last_seen_at = NULL, suspended_until = NULL WHERE username = :u"),
        {'now': datetime.utcnow(), 'name': TOMBSTONE_NAME, 'u': u})


def is_deleted(username: str) -> bool:
    """Is this username a tombstone? Its chats stay readable but take no new message."""
    user = market_db.db_get_user(username)
    return bool(user) and user.get('role') == 'deleted'


def purge_user(username: str) -> dict:
    """Delete the account. Returns a report:

        {ok, code?, username, deleted: {table: rows}, transferred: [...],
         files: {r2_deleted, r2_failed, notes}}

    `ok` False with code ROOT_ACCOUNT / USER_NOT_FOUND / ALREADY_DELETED
    means nothing was touched. Running it twice is safe.
    """
    report = {'ok': False, 'username': username, 'deleted': {}, 'transferred': [],
              'files': {'r2_deleted': 0, 'r2_failed': 0, 'notes': False}}
    if username == ROOT:
        return {**report, 'code': 'ROOT_ACCOUNT'}
    r2_keys = []
    with market_db.engine.begin() as conn:
        row = conn.execute(text('SELECT role, deleted_at FROM user WHERE username = :u'), {'u': username}).first()
        if not row:
            return {**report, 'code': 'USER_NOT_FOUND'}
        if row[0] == 'deleted' or row[1]:
            return {**report, 'code': 'ALREADY_DELETED'}
        _purge(conn, username, report, r2_keys)
    report['ok'] = True

    # After the commit: nothing below can bring the account back.
    for key in r2_keys:
        try:
            from Backend.Controller import r2_manager
            done = r2_manager.delete_image(key)
        except Exception:                             # no R2 config on this machine, network, …
            log.exception('account purge: R2 delete failed for %s', key)
            done = False
        report['files']['r2_deleted' if done else 'r2_failed'] += 1
    notes = os.path.join(BASE_DIR, '_data', 'notes', f'{username}_notes.json')
    try:
        if os.path.isfile(notes):
            os.remove(notes)
            report['files']['notes'] = True
    except OSError:
        log.exception('account purge: could not remove %s', notes)
    log.info('account purge: %s deleted=%s transferred=%s files=%s',
             username, report['deleted'], len(report['transferred']), report['files'])
    return report
