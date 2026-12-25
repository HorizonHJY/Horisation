"""The SPA shell with one page's own link-preview tags in it.

Everybody gets the same working page. Sending crawlers a separate stub needs a
user-agent list, and WeChat's in-app browser, a person, matches such lists.
"""
import html
import re

from flask import Response


def with_preview(shell, *, title, description, image):
    """`shell` (index.html) with its title, og:* and twitter:* values replaced."""
    page = re.sub(r'<title>.*?</title>', lambda _: f'<title>{html.escape(title)}</title>',
                  shell, count=1, flags=re.S)
    for name, value in (('title', title), ('description', description), ('image', image)):
        page = re.sub(rf'(<meta (?:property="og|name="twitter):{name}" content=")[^"]*',
                      lambda m, v=value: m.group(1) + html.escape(v), page)
    return page


def trip_page(index_path, plan, root_url):
    """The page behind a public trip link. `plan` is None for a dead link."""
    with open(index_path, encoding='utf-8') as f:
        page = f.read()
    if plan:
        days = plan['num_days']
        page = with_preview(page, title=f"{plan['name']} · Arch Bay",
                            description=f"{days} 天行程 · {days}-day trip",
                            image=root_url.rstrip('/') + '/travel-og.png')
    resp = Response(page, mimetype='text/html; charset=utf-8')
    resp.headers['Cache-Control'] = 'no-store'
    resp.headers['X-Robots-Tag'] = 'noindex'
    return resp
