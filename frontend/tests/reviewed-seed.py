"""Temporary: a fresh local site with four pairs who each have one sold item."""
import json, sys
from Backend.Controller import market_db as db
db.init_db()
pairs = []
for i in range(4):
    s, b = f'lin{i}', f'zhou{i}'
    for u, n in ((s, '小林'), (b, '周周')):
        db.db_create_user(u, 'local-test-only-1', 'user', email=f'{u}@example.test', display_name=n)
    r = db.send_friend_request(s, b)
    db.respond_friend_request(r['id'], b, True)
    lid = db.create_listing(s, '实木书桌', '八成新', 80.0, 'furniture', 'dm')
    room = ':'.join(sorted((s, b)))
    for who, text in ((b, '桌子还在吗？'), (s, '还在，周末可以来看。'), (b, '好，周六下午去拿。'), (s, '没问题。')):
        db.save_chat_message(room, who, text)
    pairs.append({'seller': s, 'buyer': b, 'listing': lid})
json.dump(pairs, open(sys.argv[1], 'w'))
