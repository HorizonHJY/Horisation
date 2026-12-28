"""What a public guide looks like without JavaScript, what never gets into the
page source, sitemap.xml, robots.txt or llms.txt, and the preview cards of a
profile, a listing and a trip.

Run:  python -m pytest tests/test_public_pages.py -q
The guides are published through the real API (fixtures of test_travel_guides);
the shell is the real frontend/index.html.
"""

import json
import re
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import parse_qsl
from html import unescape
from pathlib import Path

import pytest
from flask import Flask

from Backend.Controller import auth_controller, market_db, moderation_db, public_pages, travel_db, travel_guide_db
from Backend.Service import site_intro
from Backend.Service.place_names import COUNTRY_NAMES, REGION_NAMES_ZH, STATE_NAMES_ZH, place_label
from tests.test_travel_guides import (   # noqa: F401  (fixtures)
    add_entry, alice, bob, carol, new_plan, post_guide, publish, r2, root, trip, visitor)
from tests.test_travel_guides import app as guides_app   # noqa: F401

FRONTEND = Path(__file__).resolve().parents[1] / 'frontend'
FILES = ('/sitemap.xml', '/robots.txt', '/llms.txt')
EVIL = '</script></title></main><script>alert(1)</script><img src=x onerror="alert(2)">\'"&'


@pytest.fixture
def app(guides_app, tmp_path):   # noqa: F811
    shutil.copy(FRONTEND / 'index.html', tmp_path / 'index.html')
    guides_app.config['FRONTEND_DIR'] = str(tmp_path)
    guides_app.register_blueprint(public_pages.public_pages_bp)
    return guides_app


def get(c, path):
    r = c.get(path)
    assert r.status_code == 200, path
    assert 'no-store' in r.headers['Cache-Control']
    return r.get_data(as_text=True)


def page(c, gid):
    return get(c, f'/travel/guides/{gid}')


def everything(c, gid=None):
    """Every text this module can produce, joined."""
    paths = ('/', '/travel/guides', *FILES) + ((f'/travel/guides/{gid}',) if gid else ())
    return '\n'.join(get(c, p) for p in paths)


def shell():
    return (FRONTEND / 'index.html').read_text(encoding='utf-8')


# ── The text is there ─────────────────────────────────────────────────────────

def test_the_whole_guide_is_in_the_source(alice, visitor, trip):
    gid = publish(alice, trip, intro='Two slow days')
    html = page(visitor, gid)
    head, body = html.split('</head>')
    assert '<title>Kyoto — Arch Bay</title>' in head
    assert f'<link rel="canonical" href="https://horizonyhj.com/travel/guides/{gid}" />' in head
    assert 'content="日本 京都府 · Kyoto, Japan · 2 天 2 days。Two slow days"' in head
    for once in ('<title>', 'name="description"', 'og:title', 'og:description', 'og:type', 'twitter:title',
                 'twitter:description', 'og:image', 'twitter:image', 'twitter:card'):
        assert head.count(once) == 1, once
    inside = body.split('<div id="root">')[1].split('</main></div>')[0]
    # In reading order: day 1 by time, the untimed walk last, then day 2.
    marks = ['<h1>Kyoto</h1>', 'Two slow days', '第 1 天 Day 1', '09:00–10:30 <strong>Temple</strong>', '1 Temple Rd',
             '12:00 <strong>Lunch</strong>', '<strong>Walk</strong>', '第 2 天 Day 2', '<strong>Train</strong>']
    at = [inside.index(m) for m in marks]
    assert at == sorted(at)


def test_everything_the_app_needs_is_still_in_the_shell(alice, visitor, trip):
    html = page(visitor, publish(alice, trip))
    kept = [line for line in shell().splitlines()
            if line.strip() and not re.search(r'<title>|name="description"|(og|twitter):(title|description|type|image|card)|id="root"', line)]
    at = [html.index(line) for line in kept]
    assert at == sorted(at) and len(kept) > 20


def test_same_html_whoever_asks(alice, root, visitor, trip):
    path = f'/travel/guides/{publish(alice, trip)}'
    seen = {c.get(path, headers={'User-Agent': ua}).get_data()
            for c in (visitor, alice, root) for ua in ('Mozilla/5.0', 'Googlebot', 'OAI-SearchBot', 'WhatsApp')}
    assert len(seen) == 1


def test_list_sitemap_and_llms_name_every_guide(alice, visitor, monkeypatch):
    monkeypatch.setattr(travel_guide_db, 'PAGE_SIZE', 2)   # so the sitemap has to read on
    gids = []
    for n in range(5):
        pid = new_plan(alice, f'Trip {n}')
        add_entry(alice, pid, day_number=1, name=f'Stop {n}')
        gids.append(publish(alice, pid, country='US', city='Arkansas'))
    ns = {'s': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
    tree = ET.fromstring(get(visitor, '/sitemap.xml'))
    locs = [e.text for e in tree.findall('s:url/s:loc', ns)]
    base = 'https://horizonyhj.com/travel/guides'
    assert locs[:2] == ['https://horizonyhj.com/', base] and sorted(locs[2:]) == sorted(f'{base}/{g}' for g in gids)
    assert all(re.fullmatch(r'\d{4}-\d\d-\d\d', e.text) for e in tree.findall('s:url/s:lastmod', ns))
    llms = get(visitor, '/llms.txt')
    assert all(f']({base}/{g}): 美国 阿肯色州 · Arkansas, United States' in llms for g in gids)
    listed = get(visitor, '/travel/guides')
    assert [g in listed for g in gids] == [False, False, False, True, True]   # the first page, newest first


def test_no_guides_yet(visitor):
    assert '/travel/guides/' not in everything(visitor)
    ET.fromstring(get(visitor, '/sitemap.xml'))


def test_robots_lets_search_in_and_keeps_training_out(visitor, monkeypatch):
    from urllib.robotparser import RobotFileParser

    def allowed(bot):
        rp = RobotFileParser()
        rp.parse(get(visitor, '/robots.txt').splitlines())
        return rp.can_fetch(bot, 'https://horizonyhj.com/travel/guides/abc') and rp.can_fetch(bot, 'https://horizonyhj.com/api/travel/guides/abc')
    for bot in ('Googlebot', 'Bingbot', 'OAI-SearchBot', 'ChatGPT-User', 'Claude-SearchBot', 'Claude-User', 'PerplexityBot'):
        assert allowed(bot), bot
    assert not allowed('GPTBot') and not allowed('ClaudeBot')
    assert 'Sitemap: https://horizonyhj.com/sitemap.xml' in get(visitor, '/robots.txt')
    monkeypatch.setattr(public_pages, 'NO_TRAINING_BOTS', ())
    assert allowed('GPTBot') and allowed('ClaudeBot')


# ── What must not be there ────────────────────────────────────────────────────

def test_private_things_never_appear(alice, visitor, trip):
    before = everything(visitor)
    assert 'Kyoto' not in before and trip not in before   # a trip nobody published
    html = everything(visitor, publish(alice, trip))
    for private in (trip, trip.lower(), 'alice', 'bob', 'SECRET-77', 'EXPENSE-ramen', '4321', 'Left over'):
        assert private not in html, private


def test_a_trips_own_introduction_stays_with_the_trip(alice, visitor, trip):
    def say(text):
        assert alice.put(f'/api/travel/plans/{trip}', json={'intro': text}).status_code == 200
    say('TRIP-ONLY before')
    assert 'TRIP-ONLY' not in everything(visitor)
    gid = publish(alice, trip, intro='For everyone')
    say('TRIP-ONLY after')
    html = everything(visitor, gid)
    assert 'For everyone' in html and 'TRIP-ONLY' not in html
    publish(alice, trip)   # the guide's introduction taken out: the trip's does not step in
    assert 'TRIP-ONLY' not in everything(visitor, gid)


def test_notes_only_when_the_owner_shows_them(alice, visitor, trip):
    gid = publish(alice, trip, show_notes='1')
    assert 'booking SECRET-77' in page(visitor, gid)
    publish(alice, trip)
    assert 'SECRET-77' not in everything(visitor, gid)


def test_display_name_but_never_the_username(alice, visitor, trip):
    gid = publish(alice, trip)
    assert '分享' not in page(visitor, gid).split('<main')[1].split('<h2>')[0]
    with travel_db.Session() as s:
        s.add(market_db.User(username='alice', display_name='Mia <b>Chen', password='x'))
        s.commit()
    html = page(visitor, gid)
    assert 'Mia &lt;b&gt;Chen 分享' in html and 'alice' not in html


@pytest.mark.parametrize('how', ['taken down', 'unpublished', 'plan deleted'])
def test_a_guide_that_is_gone_is_gone_everywhere(alice, root, visitor, trip, how):
    gid = publish(alice, trip, intro='Two slow days')
    if how == 'taken down':
        assert root.put(f'/api/travel/guides/{gid}/taken-down', json={'taken_down': True}).status_code == 200
    elif how == 'unpublished':
        assert alice.delete(f'/api/travel/plans/{trip}/guide').status_code == 200
    else:
        assert alice.delete(f'/api/travel/plans/{trip}').status_code == 200
    for c in (visitor, alice, root):   # an admin's session changes nothing here
        html = page(c, gid)
        assert '<meta name="robots" content="noindex" />' in html and '<div id="root"></div>' in html
        assert 'Kyoto' not in html
        assert gid not in everything(c) and 'Kyoto' not in everything(c)


def test_the_plan_id_opens_nothing(alice, visitor, trip):
    publish(alice, trip)
    assert 'Temple' not in page(visitor, trip)
    assert 'Temple' not in page(visitor, 'nope')


def test_user_text_cannot_break_out(alice, visitor):
    pid = new_plan(alice, EVIL)
    add_entry(alice, pid, day_number=1, name='A ' + EVIL, address='B ' + EVIL, notes='C ' + EVIL)
    gid = publish(alice, pid, city='D ' + EVIL[:40], intro='E ' + EVIL, show_notes='1')
    for path in (f'/travel/guides/{gid}', '/travel/guides'):
        html = get(visitor, path)
        assert 'alert(1)' in html
        assert '<script>alert' not in html and '<img' not in html and 'onerror="' not in html
        assert html.count('</title>') == html.count('</main>') == 1
        assert html.count('<script') == shell().count('<script') + 1
    text = unescape(page(visitor, gid))
    for field in 'ABCE':
        assert f'{field} {EVIL}' in text
    # Not a regex replacement template either.
    pid = new_plan(alice, r'\1 \g<0> $& back')
    add_entry(alice, pid, day_number=1, name='x')
    assert r'<h1>\1 \g&lt;0&gt; $&amp; back</h1>' in page(visitor, publish(alice, pid))


def test_control_characters_are_dropped(alice, visitor):
    pid = new_plan(alice, 'a\x00b\x1b\x85c')
    add_entry(alice, pid, day_number=1, name='d\x07e')
    html = everything(visitor, publish(alice, pid))
    assert '<h1>abc</h1>' in html and '<strong>de</strong>' in html
    assert not re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', html)


def test_a_title_cannot_forge_a_link_in_llms_txt(alice, visitor):
    pid = new_plan(alice, 'a](https://evil.test)\n# Heading\n- [b')
    add_entry(alice, pid, day_number=1, name='<x>\n## y')
    gid = publish(alice, pid)
    lines = get(visitor, '/llms.txt').splitlines()
    mine = [n for n in lines if gid in n]
    assert len(mine) == 1 and mine[0].startswith(r'- [a\](https://evil.test) \# Heading - \[b](https://horizonyhj.com/')
    assert not any(n.startswith(('# Heading', '## y')) for n in lines)


# ── What the site is ──────────────────────────────────────────────────────────

def test_the_home_page_says_what_the_site_is_in_both_languages(visitor):
    html = get(visitor, '/')
    assert html == get(visitor, '/home') == get(visitor, '/?shell=1')
    head, body = html.split('</head>')
    assert '<title>Arch Bay</title>' in head and '<link rel="canonical" href="https://horizonyhj.com/" />' in head
    for once in ('<title>', 'name="description"', 'og:title', 'og:description', 'og:type', 'twitter:description'):
        assert head.count(once) == 1, once
    inside = body.split('<div id="root"><main class="plain-page">')[1].split('</main></div>')[0]
    llms = get(visitor, '/llms.txt')
    for lang, heading, paragraphs in site_intro.INTRO:
        assert f'<section lang="{lang}">\n<h1>{heading}</h1>' in inside
        for text in (heading, *paragraphs):
            assert text in unescape(inside) and text in llms
    assert '二手集市' in inside and 'second-hand market' in inside
    # "Without an account" is true: nav.js opens both pages to a guest.
    nav = (FRONTEND / 'src/nav.js').read_text(encoding='utf-8')
    for path in ('/market', '/travel'):
        assert re.search(rf"to: '{path}',[^\n]*guest: true", nav), path


def test_the_same_summary_on_every_page(visitor):
    line = f'content="{site_intro.SUMMARY_ZH}{site_intro.SUMMARY_EN}"'
    assert shell().count(line) == 3 and get(visitor, '/').split('</head>')[0].count(line) == 3


def test_the_home_page_wins_over_the_catch_all():
    """app.py registers this blueprint, then a catch-all with the same '/'."""
    a = Flask('order')
    a.register_blueprint(public_pages.public_pages_bp)
    a.add_url_rule('/', 'shell', defaults={'path': ''})
    a.add_url_rule('/<path:path>', 'shell')
    match = a.url_map.bind('x').match
    assert match('/')[0] == match('/home')[0] == 'public_pages.home_page'
    assert match('/market')[0] == 'public_pages.market_page'
    assert match('/board')[0] == 'shell'


# ── People keep their page ────────────────────────────────────────────────────

def test_any_failure_still_serves_the_plain_shell(alice, visitor, trip, app, monkeypatch):
    gid = publish(alice, trip)
    monkeypatch.setattr(public_pages, '_guide_body', lambda g: 1 / 0)
    assert page(visitor, gid) == shell()
    monkeypatch.setattr(public_pages, '_intro_body', lambda: 1 / 0)
    assert get(visitor, '/') == shell()
    Path(app.config['FRONTEND_DIR'], 'index.html').write_text('<html>no head end</html>')
    assert page(visitor, gid) == '<html>no head end</html>'


def test_place_names_cover_what_can_be_published():
    assert set(travel_guide_db.COUNTRIES) <= set(COUNTRY_NAMES)
    zh = (FRONTEND / 'src/i18n/zh.js').read_text(encoding='utf-8')
    for state in travel_guide_db.US_STATES:
        assert f'"{state}": "{STATE_NAMES_ZH[state]}"' in zh
    assert place_label('US', 'Arkansas') == '美国 阿肯色州 · Arkansas, United States'
    regions = (FRONTEND / 'src/i18n/regions.js').read_text(encoding='utf-8').split('REGIONS = {')[1].split('\n}')[0]
    assert regions.count('=') == sum(len(r) for c, r in REGION_NAMES_ZH.items() if c != 'US') > 1000
    assert place_label('CN', 'Fujian') == '中国 福建省 · Fujian, China'
    assert place_label('CN', '福建') == '中国 福建 · 福建, China'   # typed, and shown as typed
    assert place_label('XX', 'Oz') == 'XX Oz · Oz, XX' and place_label('JP', '') == '日本 · Japan'


# ── Cards of a shared profile, listing and trip ───────────────────────────────

SITE = 'https://horizonyhj.com'
WECHAT = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) Mobile/15E148 MicroMessenger/8.0.50'


@pytest.fixture
def people(app, monkeypatch):
    """Add a person or a listing; both live in the temporary database."""
    engine = travel_db.engine
    for mod in (market_db, moderation_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', travel_db.Session)
    market_db.Base.metadata.create_all(engine)
    moderation_db.Base.metadata.create_all(engine)

    def add(row):
        with travel_db.Session() as s:
            s.add(row)
            s.commit()
            return getattr(row, 'id', None)
    return add


def person(username='mia', **kw):
    return market_db.User(**{'username': username, 'display_name': 'Mia', 'password': 'PW-1', 'email': 'e@x.test',
                             'phone': '314-555', 'wechat': 'wx-mia', **kw})


def listing(photo='https://img.x/chair.jpg', **kw):
    row = market_db.Listing(**{'seller_username': 'mia', 'title': 'Oak chair', 'description': 'Used one year',
                               'price': 45.0, 'category': 'home', 'contact': 'CONTACT-9', **kw})
    if photo:
        row.images = [market_db.ListingImage(r2_url=photo, r2_key='k')]
    return row


def hide(kind, target):
    with travel_db.Session() as s:
        s.add(moderation_db.HiddenContent(target_type=kind, target_id=target, hidden_by='root'))
        s.commit()


def card(c, path):
    """The preview tags of a page: {name: content}. Each may be there once."""
    head = get(c, path).split('</head>')[0]
    tags = re.findall(r'<meta (?:name|property)="([^"]+)" content="([^"]*)"', head)
    names = [n for n, _ in tags]
    assert len(names) == len(set(names)), names
    return {n: unescape(v) for n, v in tags}


def test_a_profile_card_has_the_name_and_the_avatar(people, visitor):
    people(person(bio='Weekend hiker', avatar_url='https://img.x/avatars/mia.jpg'))
    got = card(visitor, '/u/mia')
    assert got['og:title'] == got['twitter:title'] == 'Mia 的主页'
    assert got['og:description'] == 'Weekend hiker' and got['og:url'] == f'{SITE}/u/mia'
    assert got['og:image'] == got['twitter:image'] == 'https://img.x/avatars/mia.jpg'
    assert got['twitter:card'] == 'summary' and got['robots'] == 'noindex'
    html = get(visitor, '/u/mia')
    assert '<title>Mia 的主页 — Arch Bay</title>' in html
    for private in ('PW-1', 'e@x.test', '314-555', 'wx-mia'):
        assert private not in html, private


def test_a_built_in_avatar_is_sent_as_png(people, visitor):
    people(person(avatar_url='/avatars/fox.svg'))
    assert card(visitor, '/u/mia')['og:image'] == f'{SITE}/avatars/fox.png'
    for preset in auth_controller.AVATAR_PRESETS:   # run scripts/build_avatar_png.sh after adding one
        assert (FRONTEND / f'public/avatars/{preset}.png').read_bytes().startswith(b'\x89PNG'), preset


def test_a_profile_without_picture_bio_or_name(people, visitor):
    people(person(display_name=''))
    got = card(visitor, '/u/mia')
    assert got['og:title'] == 'mia 的主页' and got['og:description'] == site_intro.SUMMARY_ZH
    assert got['og:image'] == f'{SITE}/android-chrome-512x512.png'
    assert (FRONTEND / 'public/android-chrome-512x512.png').exists()


@pytest.mark.parametrize('instant,query,expected', json.loads(
    Path(__file__).with_name('arch_dates.json').read_text()))
def test_market_calendar(instant, query, expected):
    image = public_pages._market_image(datetime.fromisoformat(instant), dict(parse_qsl(query.lstrip('?'))))
    assert image == (f'market-og-{expected}.png' if expected else 'market-og.png')


def test_the_market_card(visitor, monkeypatch):
    class Christmas(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 25, 12, tzinfo=tz)

    monkeypatch.setattr(public_pages, 'datetime', Christmas)
    for season in ('spring', 'summer', 'autumn', 'winter'):
        got = card(visitor, '/market?holiday=none&season=' + season)
        name = f'market-og-{season}.png'
        assert got['og:image'] == got['twitter:image'] == f'{SITE}/{name}'
        assert (FRONTEND / 'public' / name).read_bytes().startswith(b'\x89PNG')
    for path in ('/market', '/market/', '/market?tab=wanted'):
        got = card(visitor, path)
        assert got['og:title'] == got['twitter:title'] == '圣路易斯二手集市 St. Louis second-hand market'
        assert got['description'] == got['og:description'] == got['twitter:description'] == ''
        assert got['og:url'] == f'{SITE}/market' and 'robots' not in got
        assert got['og:image'] == got['twitter:image'] == f'{SITE}/market-og.png'
        assert got['twitter:card'] == 'summary_large_image' and '换汇' not in str(got)
    assert (FRONTEND / 'public/market-og.png').read_bytes().startswith(b'\x89PNG')


def test_a_listing_card(people, visitor):
    people(person())
    path = f'/market/l/{people(listing())}'
    got = card(visitor, path)
    assert got['og:title'] == 'Oak chair · $45' and got['og:description'] == 'Used one year'
    assert got['og:image'] == 'https://img.x/chair.jpg' and got['twitter:card'] == 'summary_large_image'
    assert got['og:type'] == 'product' and got['product:price:amount'] == '45.0' and 'robots' not in got
    assert 'CONTACT-9' not in get(visitor, path)
    plain = card(visitor, f"/market/l/{people(listing(photo=None, description='', price=12.5))}")
    assert plain['og:description'] == 'For sale on Arch Bay — $12.50.' and plain['og:image'] == f'{SITE}/og-default.png'


def test_a_paused_listing_shows_its_title_and_price_only(people, visitor):
    people(person())
    path = f"/market/l/{people(listing(status='paused'))}"
    assert card(visitor, path)['og:title'] == 'Oak chair · $45'
    assert 'Used one year' not in get(visitor, path) and 'chair.jpg' not in get(visitor, path)


def test_a_trip_card_has_the_name_and_the_days_only(alice, visitor, trip, people):
    got = card(visitor, f'/t/{trip}')
    assert got['og:title'] == 'Kyoto · Travel Planner' and got['og:description'] == '2 天行程 · Arch Bay'
    assert got['og:image'] == f'{SITE}/travel-og.png' and got['robots'] == 'noindex'
    for private in ('alice', 'Temple', 'SECRET-77', 'EXPENSE-ramen'):
        assert private not in get(visitor, f'/t/{trip}'), private


def test_nothing_to_show(people, visitor):
    people(person())
    gone, sold_by_hidden = people(listing()), people(listing(seller_username='zed'))
    people(person('zed'))
    hide('listing', gone)
    hide('user', 'zed')
    for path in ('/u/nobody', '/u/zed', '/market/l/nope', f'/market/l/{gone}', f'/market/l/{sold_by_hidden}', '/t/NOPE'):
        html = get(visitor, path)
        assert 'noindex' in html and '<div id="root"></div>' in html and 'Oak chair' not in html, path


def test_wechat_opens_the_app_like_everyone_else(people, visitor, trip):
    """Its browser says MicroMessenger. It used to be taken for a crawler and
    got a page that reloaded itself for ever (listing) or an empty one (trip)."""
    people(person())
    for path in ('/u/mia', f'/market/l/{people(listing())}', f'/t/{trip}'):
        html = visitor.get(path, headers={'User-Agent': WECHAT}).get_data(as_text=True)
        assert html == get(visitor, path)
        assert '/src/main.jsx' in html and 'http-equiv="refresh"' not in html


def test_a_name_cannot_break_out_of_the_card(people, visitor):
    people(person(display_name=EVIL, bio=EVIL))
    for path in ('/u/mia', f'/market/l/{people(listing(title=EVIL, description=EVIL))}'):
        html = get(visitor, path)
        assert '<script>alert' not in html and '<img src=x' not in html
        assert EVIL in card(visitor, path)['og:title']
