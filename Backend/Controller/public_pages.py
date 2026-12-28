"""
public_pages.py
What a reader without JavaScript gets: search engines, AI assistants, anyone who
opens "view source", and the app that draws a preview card for a shared link.

The home page (/ and /home), /travel/guides, /travel/guides/<id>, /u/<username>,
/market, /market/l/<id> and /t/<id> are the same index.html everybody gets, with the
page's title, description and picture in the head and its text inside #root.
React replaces what is in #root when it starts, and the text is hidden as soon
as scripts run, so people see the page they always saw. Everyone gets the same
HTML; nothing here looks at the User-Agent. (WeChat's own browser names itself
like a crawler: a page only for crawlers is what people there would get.)

/sitemap.xml, /robots.txt and /llms.txt are built from the same guides on every
request, so a guide that is unpublished or taken down is gone from them at once.

Everything is read as a visitor, whoever is asking. For guides the field lists
of travel_guide_db decide what is public; a profile, a listing and a trip show
only what their function names here. The text is written by users: every value
goes through _e() (HTML) or _md().
"""

import json
import re
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from flask import Blueprint, Response, current_app, request

from Backend.Controller import market_db, travel_db, travel_guide_db as guides
from Backend.Service.place_names import place_label
from Backend.Service.site_intro import INTRO, SUMMARY_EN, SUMMARY_ZH
from Backend.Service.visibility import exclude_for

public_pages_bp = Blueprint('public_pages', __name__)

SITE = 'https://horizonyhj.com'
NAME = 'Arch Bay'
LIST_PATH = '/travel/guides'
# Crawlers that collect text for training models. The ones that fetch a page to
# answer a question or to build a search index (OAI-SearchBot, ChatGPT-User,
# Claude-SearchBot, Claude-User, Googlebot...) are separate and stay allowed.
# Empty this tuple to allow training too.
NO_TRAINING_BOTS = ('GPTBot', 'ClaudeBot')

TYPES = {   # as travel.type in the dictionaries
    'breakfast': '早饭 Breakfast', 'brunch': '早午饭 Brunch', 'lunch': '午饭 Lunch', 'dinner': '晚饭 Dinner',
    'hiking': '徒步 Hiking', 'shopping': '逛街 Shopping', 'attraction': '景点 Sights', 'transport': '交通 Transport',
    'hotel': '酒店 Hotel', 'bar': '酒吧 Bar', 'leisure': '休闲 Leisure', 'other': '其他 Other',
}
_REPLACED = re.compile(
    r'\s*(?:<title>.*?</title>'
    r'|<meta\s+(?:name="(?:description|twitter:(?:title|description|image|card))"'
    r'|property="og:(?:title|description|type|image)")[^>]*>)', re.S)
_ROOT = '<div id="root">'
_CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')   # not allowed in HTML


class _Gone(Exception):
    """Nothing here for a visitor: never there, taken down or hidden."""


def _e(value):
    return escape(_CONTROL.sub('', str(value or '')), quote=True)


def _one_line(value):
    return ' '.join(_CONTROL.sub('', str(value or '')).split())


def _md(value):
    """One line of Markdown text that cannot open a [link](), a tag or a heading.
    A bare address someone typed stays as they typed it, as on the page."""
    return re.sub(r'([\\`*_\[\]<>#])', r'\\\1', _one_line(value))


def _clip(text, limit=180):
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def _day(updated_at):
    """The date the site shows: Chicago's."""
    at = datetime.fromisoformat(updated_at).replace(tzinfo=timezone.utc)
    return at.astimezone(ZoneInfo('America/Chicago')).date().isoformat()


def _guide_url(guide):
    return f"{SITE}{LIST_PATH}/{guide['id']}"


def _facts(guide):
    """Place, length, who shared it, when: the line under the title."""
    n = guide['num_days']
    return [place_label(guide['country'], guide['city']), f"{n} 天 {n} {'day' if n == 1 else 'days'}",
            *([f"{guide['shared_by']} 分享"] if guide['shared_by'] else [])]


def _summary(guide):
    stops = guide['intro'] or '、'.join(e['name'] or '' for e in guide.get('entries', ()))
    return _clip(_one_line('。'.join(filter(None, [' · '.join(_facts(guide)[:2]), stops]))))


def _every_guide():
    """All cards a visitor can open, newest first."""
    seen, offset, more = {}, 0, True
    while more:
        cards, more = guides.list_guides(offset=offset)
        offset += len(cards)
        seen.update((c['id'], c) for c in cards)
    return list(seen.values())


# ── Pages ─────────────────────────────────────────────────────────────────────

def _guide_body(guide):
    out = [f"<h1>{_e(guide['title'])}</h1>",
           f"<p>{_e(' · '.join(_facts(guide)))} · <time>{_day(guide['updated_at'])}</time></p>"]
    if guide['intro']:
        out.append(f"<p>{_e(guide['intro'])}</p>")
    for n in range(1, guide['num_days'] + 1):
        items = []
        for e in guide['entries']:
            if e['day_number'] != n:
                continue
            when = '–'.join(filter(None, (e['time_start'], e['time_end'])))
            items.append(
                f"<li>{_e(when) + ' ' if when else ''}<strong>{_e(e['name'])}</strong>"
                f" ({TYPES.get(e['type'], TYPES['other'])})"
                + ''.join(f'<br>{_e(e[k])}' for k in ('address', 'notes') if e.get(k)) + '</li>')
        out.append(f"<h2>第 {n} 天 Day {n}</h2>"
                   + (f"<ol>{''.join(items)}</ol>" if items else '<p>这天还没有安排。Nothing planned.</p>'))
    out.append(f'<p><a href="{LIST_PATH}">更多公开攻略 More public guides</a></p>')
    return '\n'.join(out)


def _list_body(cards):
    items = ''.join(
        f"<li><a href=\"{LIST_PATH}/{_e(g['id'])}\">{_e(g['title'])}</a><br>{_e(' · '.join(_facts(g)))}"
        + (f"<br>{_e(g['intro'])}" if g['intro'] else '') + '</li>' for g in cards)
    return f'<h1>公开旅行攻略 Public travel guides</h1>\n<ul>{items}</ul>'


def _intro_body():
    return '\n'.join(
        [f'<section lang="{lang}">\n<h1>{_e(heading)}</h1>\n' + '\n'.join(f'<p>{_e(p)}</p>' for p in paragraphs)
         + '\n</section>' for lang, heading, paragraphs in INTRO]
        + [f'<p><a href="{LIST_PATH}">公开旅行攻略 Public travel guides</a></p>'])


def _fill(shell, title, description, url, kind, body='',
          image=f'{SITE}/og-default.png', square=False, more=()):
    """The built index.html with this page's head tags and its text in #root.
    `image` is a full address, PNG or JPEG: preview cards take nothing else."""
    body = body or f'<h1>{_e(title)}</h1>\n<p>{_e(description)}</p>'
    head, end, rest = shell.partition('</head>')
    if not end or _ROOT not in rest:
        raise ValueError('index.html has no </head> or no #root')
    tags = ''.join(f'\n    {t}' for t in (
        f'<title>{_e(title)}{"" if title == NAME else f" — {NAME}"}</title>',
        f'<meta name="description" content="{_e(description)}" />',
        f'<link rel="canonical" href="{_e(url)}" />',
        f'<meta property="og:title" content="{_e(title)}" />',
        f'<meta property="og:description" content="{_e(description)}" />',
        f'<meta property="og:type" content="{kind}" />',
        f'<meta property="og:url" content="{_e(url)}" />',
        f'<meta property="og:image" content="{_e(image)}" />',
        f'<meta name="twitter:card" content="{"summary" if square else "summary_large_image"}" />',
        f'<meta name="twitter:title" content="{_e(title)}" />',
        f'<meta name="twitter:description" content="{_e(description)}" />',
        f'<meta name="twitter:image" content="{_e(image)}" />',
        *more,
        # Only a browser that runs scripts hides the text, before it is drawn.
        '<style>.has-js .plain-page{display:none}</style>',
        "<script>document.documentElement.classList.add('has-js')</script>",
    ))
    page = f'{_ROOT}<main class="plain-page">\n{body}\n</main>'
    return _REPLACED.sub('', head) + tags + '\n  ' + end + rest.replace(_ROOT, page, 1)


def _respond(text, mimetype='text/html'):
    resp = Response(text, content_type=f'{mimetype}; charset=utf-8')
    # As serve_react sends the shell; and a guide taken down must not linger.
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp


_NOINDEX = '<meta name="robots" content="noindex" />'


def _page(make):
    """`make(shell)` returns the filled page. If that fails, people still get the
    plain shell, which is all the app needs."""
    with open(f"{current_app.config['FRONTEND_DIR']}/index.html", encoding='utf-8') as f:
        shell = f.read()
    try:
        return _respond(make(shell))
    except (guides.GuideError, _Gone):
        # Gone, taken down or never there: the app says so. Keep it out of search.
        return _respond(shell.replace('</head>', f'  {_NOINDEX}\n  </head>', 1))
    except Exception:
        current_app.logger.exception('Public page fell back to the plain shell')
        return _respond(shell)


@public_pages_bp.route('/')
@public_pages_bp.route('/home')
def home_page():
    return _page(lambda shell: _fill(
        shell, NAME, f'{SUMMARY_ZH}{SUMMARY_EN}', f'{SITE}/', 'website', _intro_body()))


@public_pages_bp.route(f'{LIST_PATH}/<guide_id>', strict_slashes=False)
def guide_page(guide_id):
    def make(shell):
        g = guides.get_guide(guide_id)
        return _fill(shell, _one_line(g['title']), _summary(g), _guide_url(g), 'article', _guide_body(g))
    return _page(make)


@public_pages_bp.route(LIST_PATH, strict_slashes=False)
def guide_list_page():
    """The first page of the list; the sitemap has every guide."""
    return _page(lambda shell: _fill(
        shell, '公开旅行攻略 Public travel guides',
        'Arch Bay 用户分享的旅行攻略，按天列出时间、地点和地址。Day-by-day travel guides shared by Arch Bay members.',
        SITE + LIST_PATH, 'website', _list_body(guides.list_guides()[0])))


# ── Shared links ──────────────────────────────────────────────────────────────
# A person's page and a trip stay out of search engines: whoever shares one means
# to show it to the people they send it to.

def _avatar(url):
    """The profile picture as preview cards can draw it. The built-in ones are
    SVG, so each has a PNG twin (scripts/build_avatar_png.sh)."""
    if url and url.startswith('/avatars/'):
        return SITE + url.replace('.svg', '.png')
    return url or f'{SITE}/android-chrome-512x512.png'


@public_pages_bp.route('/u/<username>', strict_slashes=False)
def profile_page(username):
    def make(shell):
        u = market_db.db_get_user(username)
        if not u or username in exclude_for(None).hidden.get('user', ()):
            raise _Gone
        title = f"{_one_line(u['display_name']) or username} 的主页"
        about = _one_line(u.get('bio')) or SUMMARY_ZH
        return _fill(shell, title, about, f'{SITE}/u/{quote(username)}', 'profile',
                     image=_avatar(u['avatar_url']), square=True, more=(_NOINDEX,))
    return _page(make)


_CALENDAR = json.loads((Path(__file__).resolve().parents[2] /
                        'frontend/src/holiday/calendar.json').read_text(encoding='utf-8'))
_SEASONS = ('winter', 'spring', 'summer', 'autumn')


def _market_image(now, args):
    """Mirror seasonAt using the same Chicago holiday table. Never interpolate raw query text."""
    day = now.astimezone(ZoneInfo('America/Chicago')).date()
    iso = day.isoformat()
    holiday = args.get('holiday')
    season = args.get('season')
    if holiday in _CALENDAR or season == 'none':
        return 'market-og.png'
    if holiday != 'none':
        for entry in _CALENDAR.values():
            if 'yearly' in entry:
                start, end = entry['yearly']
                md = iso[5:]
                active = start <= md <= end if start <= end else md >= start or md <= end
            else:
                span = entry['dates'].get(str(day.year))
                active = span and span[0] <= iso <= span[1]
            if active:
                return 'market-og.png'
    if season not in _SEASONS:
        season = _SEASONS[day.month // 3 % 4]
    return f'market-og-{season}.png'


@public_pages_bp.route('/market', strict_slashes=False)
def market_page():
    return _page(lambda shell: _fill(
        shell, '圣路易斯二手集市 St. Louis second-hand market',
        '',   # Horizon wants the card without a line under the title
        f'{SITE}/market', 'website', image=f'{SITE}/{_market_image(datetime.now(timezone.utc), request.args)}'))


@public_pages_bp.route('/market/l/<listing_id>', strict_slashes=False)
def listing_page(listing_id):
    def make(shell):
        item = market_db.get_listing(listing_id)
        if not item or not exclude_for(None).allows('listing', listing_id, item['seller_username']):
            raise _Gone
        price = f"${item['price']:.2f}".removesuffix('.00')
        title = f"{_one_line(item['title'])} · {price}"
        # Paused: title and price only, as the API tells a visitor.
        paused = item['status'] == 'paused'
        about = ('This listing is paused for now.' if paused
                 else _clip(_one_line(item['description']), 120) or f'For sale on Arch Bay — {price}.')
        photo = {} if paused or not item['images'] else {'image': item['images'][0]['url']}
        return _fill(shell, title, about, f'{SITE}/market/l/{listing_id}', 'product', **photo,
                     more=(f'<meta property="product:price:amount" content="{item["price"]}" />',))
    return _page(make)


@public_pages_bp.route('/t/<plan_id>', strict_slashes=False)
def trip_page(plan_id):
    """The name and the number of days, for whoever has the link. Nothing else."""
    def make(shell):
        plan = travel_db.get_plan(plan_id)
        if not plan:
            raise _Gone
        title = f"{_one_line(plan['name']) or '旅行规划'} · Travel Planner"
        about = f"{plan['num_days'] or 1} 天行程 · Arch Bay"
        return _fill(shell, title, about, f"{SITE}/t/{plan['id']}", 'article',
                     image=f'{SITE}/travel-og.png', more=(_NOINDEX,))
    return _page(make)


# ── Files for crawlers ────────────────────────────────────────────────────────

@public_pages_bp.route('/sitemap.xml')
def sitemap():
    urls = [f'<url><loc>{SITE}{path}</loc></url>' for path in ('/', LIST_PATH)]
    urls += [f"<url><loc>{_e(_guide_url(g))}</loc><lastmod>{_day(g['updated_at'])}</lastmod></url>"
             for g in _every_guide()]
    return _respond('<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                    + '\n'.join(urls) + '\n</urlset>\n', 'application/xml')


@public_pages_bp.route('/robots.txt')
def robots():
    # /api/ stays open: a crawler that runs the app needs it to draw a guide.
    # Nothing here may name a private address; this file is read by everyone.
    closed = ''.join(f'User-agent: {bot}\nDisallow: /\n\n' for bot in NO_TRAINING_BOTS)
    return _respond(f'{closed}User-agent: *\nDisallow:\n\nSitemap: {SITE}/sitemap.xml\n', 'text/plain')


@public_pages_bp.route('/llms.txt')
def llms():
    lines = [f"- [{_md(g['title'])}]({_guide_url(g)}): {_md(_summary(g))}" for g in _every_guide()]
    intro = '\n\n'.join('\n\n'.join([f'## {heading}', *paragraphs]) for _, heading, paragraphs in INTRO)
    return _respond(f"""# Arch Bay

> {SUMMARY_ZH} {SUMMARY_EN}

{intro}

## Reading the travel guides

Each guide page has its full text in the HTML: title, place, and for every day the stops with times and addresses. No JavaScript is needed. Guides are written by members, in the language they chose. When using one, please link to its page.

- [All public guides 公开旅行攻略]({SITE}{LIST_PATH})
- [Sitemap]({SITE}/sitemap.xml)

## Travel guides 旅行攻略

{chr(10).join(lines) or 'None yet.'}
""", 'text/plain')
