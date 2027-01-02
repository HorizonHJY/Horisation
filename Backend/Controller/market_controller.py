"""
market_controller.py
Flask Blueprint for the second-hand marketplace feature.
All routes require login. Images are uploaded to Cloudflare R2.
Listing metadata is stored in SQLite via market_db.py.
"""

from flask import Blueprint, request, jsonify, Response

from Backend.Controller.auth_controller import login_required, login_optional, admin_required, ai_consent_required
from Backend.Controller import market_db, r2_manager, xp_db
from Backend.Controller.user_manager import user_manager
from Backend.Service import export_card, export_collection, export_pdf
from Backend.Service.visibility import exclude_for
from Backend.Service.content_filter import check as content_blocked

market_bp = Blueprint('market', __name__, url_prefix='/api/market')

MAX_IMAGES         = 3


def _exclusion():
    user = request.current_user
    return exclude_for(user['username'] if user else None)


def _visible(rows, kind, owner):
    exclusion = _exclusion()
    return [row for row in rows if exclusion.allows(kind, row['id'], row[owner])]



def _err(code, message, http_status=400, **params):
    """One shape for every failed response: `code` is the machine-readable
    key a bilingual client translates (errors.<code> in the frontend
    dictionary), `error` stays the English sentence older clients print, and
    `params` carries whatever the translated sentence interpolates."""
    body = {'ok': False, 'code': code, 'error': message}
    if params:
        body['params'] = params
    return jsonify(body), http_status


class _FieldError(ValueError):
    """A validation failure that knows its error code. str() is still the
    English sentence so existing callers that only read the message work."""
    def __init__(self, code, message, **params):
        super().__init__(message)
        self.code = code
        self.params = params


def _field_err(exc):
    """Response for a ValueError raised by _validate_listing_fields."""
    code = getattr(exc, 'code', 'INVALID_FIELDS')
    return _err(code, str(exc), 400, **getattr(exc, 'params', {}))


def _validate_listing_fields(data, *, partial=False):
    """Normalize create/edit fields together; raise ValueError for bad input."""
    import math
    fields = {}
    for key in ('title', 'description'):
        if not partial or key in data:
            value = data.get(key)
            if not isinstance(value, str) or not value.strip():
                raise _FieldError(f'{key.upper()}_REQUIRED', f'{key.capitalize()} is required.')
            value = value.strip()
            if key == 'title' and len(value) > 100:
                raise _FieldError('TITLE_TOO_LONG', 'Title must be at most 100 characters.', max=100)
            fields[key] = value
    for key, label in (('price', 'Price'), ('original_price', 'Original price'),
                       ('delivery_fee', 'Delivery fee')):
        if key not in data and (partial or key != 'price'):
            continue
        raw = data.get(key)
        if key != 'price' and (raw is None or raw == ''):
            fields[key] = None
            continue
        code = f'{key.upper()}_INVALID'
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise _FieldError(code, f'{label} must be a number.')
        if isinstance(raw, bool) or not math.isfinite(value):
            raise _FieldError(code, f'{label} must be a finite number.')
        if value < 0:
            raise _FieldError(code, f'{label} cannot be negative.')
        fields[key] = value
    if not partial or 'category' in data:
        category = data.get('category', 'other')
        if not isinstance(category, str) or not market_db.category_slug_valid(category.strip()):
            raise _FieldError('INVALID_CATEGORY', 'Invalid category.')
        fields['category'] = category.strip()
    if 'status' in data:
        if data['status'] not in ('active', 'reserved', 'paused', 'sold', 'removed'):
            raise _FieldError('INVALID_STATUS', 'Invalid status.')
        # Status changes must go through the dedicated transition endpoints.
        if partial or data['status'] != 'active':
            raise _FieldError('STATUS_VIA_ACTION', 'Use the listing status action to change status.')
    if 'negotiable' in data:
        fields['negotiable'] = bool(data['negotiable'])
    return fields


_validate_image = r2_manager.validate_image   # sublets still read the bare message
_check_image    = r2_manager.check_image

# ── Categories ───────────────────────────────────────────────────────────────

@market_bp.route('/categories', methods=['GET'])
@login_optional
def list_categories():
    """Return active categories for create/edit forms."""
    return jsonify({'ok': True, 'categories': market_db.get_categories(active_only=True)})


@market_bp.route('/categories/all', methods=['GET'])
@admin_required
def list_all_categories():
    """Admin: return all categories including inactive ones."""
    return jsonify({'ok': True, 'categories': market_db.get_categories(active_only=False)})


@market_bp.route('/categories', methods=['POST'])
@admin_required
def create_category():
    data     = request.get_json() or {}
    slug     = data.get('slug', '').strip()
    label    = data.get('label', '').strip()
    label_zh = (data.get('label_zh') or '').strip()
    order    = int(data.get('order', 0))
    active   = bool(data.get('active', True))
    icon     = data.get('icon', 'fa-tag').strip() or 'fa-tag'
    if not slug or not label:
        return _err('SLUG_LABEL_REQUIRED', 'slug and label are required.')
    # Both languages are required so a Chinese-mode member never sees an
    # English-only category. Rows created before this rule keep working:
    # the client falls back to `label` when `label_zh` is empty.
    if not label_zh:
        return _err('LABEL_ZH_REQUIRED', 'label_zh (Chinese name) is required.')
    cat = market_db.upsert_category(slug, label, order, active, icon, label_zh)
    return jsonify({'ok': True, 'category': cat}), 201


@market_bp.route('/categories/<slug>', methods=['PUT'])
@admin_required
def update_category(slug):
    data     = request.get_json() or {}
    label    = data.get('label', '').strip()
    label_zh = (data.get('label_zh') or '').strip()
    order    = int(data.get('order', 0))
    active   = bool(data.get('active', True))
    icon     = data.get('icon', 'fa-tag').strip() or 'fa-tag'
    if not label:
        return _err('LABEL_REQUIRED', 'label is required.')
    if not label_zh:
        return _err('LABEL_ZH_REQUIRED', 'label_zh (Chinese name) is required.')
    cat = market_db.upsert_category(slug, label, order, active, icon, label_zh)
    return jsonify({'ok': True, 'category': cat})


@market_bp.route('/categories/<slug>', methods=['DELETE'])
@admin_required
def delete_category_route(slug):
    ok = market_db.delete_category(slug)
    if not ok:
        return _err('CATEGORY_NOT_FOUND', 'Category not found.', 404)
    return jsonify({'ok': True})


# ── Browse all active listings ────────────────────────────────────────────────

@market_bp.route('/listings', methods=['GET'])
@login_optional
def list_listings():
    """Browse listings, paged newest-first.

    Query:
      limit  — rows per page, 1..200 (default 100)
      offset — rows to skip (default 0)

    Reserved listings owned by the signed-in buyer are appended only on the
    first page so they stay visible for receipt-confirm without multiplying
    across pages.
    """
    me = request.current_user['username'] if request.current_user else None
    try:
        limit = int(request.args.get('limit', 100))
    except (TypeError, ValueError):
        limit = 100
    try:
        offset = int(request.args.get('offset', 0))
    except (TypeError, ValueError):
        offset = 0
    limit  = max(1, min(limit, 200))
    offset = max(0, offset)

    listings = market_db.get_all_listings(status='active',
                                          limit=limit + 1, offset=offset, exclusion=_exclusion()) or []
    has_more = len(listings) > limit
    listings = listings[:limit]

    if me and offset == 0:
        extra = market_db.get_reserved_listings_for_buyer(me)
        if extra:
            seen = {l['id'] for l in listings}
            listings = listings + [l for l in extra if l['id'] not in seen]

    total = market_db.count_listings(status='active', exclusion=_exclusion())
    return jsonify({'ok': True, 'listings': listings,
                    'has_more': has_more, 'offset': offset,
                    'limit': limit, 'total': total})


# ── Create listing ────────────────────────────────────────────────────────────

@market_bp.route('/listings', methods=['POST'])
@login_required
def create_listing():
    seller = request.current_user['username']

    try:
        fields = _validate_listing_fields(request.form)
    except ValueError as exc:
        return _field_err(exc)
    title, description = fields['title'], fields['description']
    if content_blocked(title + '\n' + description):
        return _err('CONTENT_BLOCKED', 'Content is not allowed.', 422)
    category, price = fields['category'], fields['price']
    original_price = fields.get('original_price')

    # New shape: two boolean fields chosen independently. Legacy clients
    # that still send delivery_type keep working because the server derives
    # whichever side the caller didn't send.
    _truthy = {'1', 'true', 'True', 'on', 'yes'}
    raw_p = request.form.get('pickup_available')
    raw_d = request.form.get('delivery_available')
    pickup_available   = (raw_p in _truthy) if raw_p is not None else None
    delivery_available = (raw_d in _truthy) if raw_d is not None else None
    if pickup_available is None and delivery_available is None:
        delivery_type = request.form.get('delivery_type', 'pickup').strip()
        if delivery_type not in ('pickup', 'delivery', 'both'):
            delivery_type = 'pickup'
        pickup_available   = delivery_type in ('pickup', 'both')
        delivery_available = delivery_type in ('delivery', 'both')
    if not pickup_available and not delivery_available:
        pickup_available = True
    delivery_fee = fields.get('delivery_fee')

    files = request.files.getlist('images')
    if len(files) > MAX_IMAGES:
        return _err('TOO_MANY_IMAGES', f'Maximum {MAX_IMAGES} images allowed.', max=MAX_IMAGES)

    # Validate all images before uploading anything
    for f in files:
        if f and f.filename:
            problem = _check_image(f)
            if problem:
                code, message, params = problem
                return _err(code, message, 400, **params)

    # Create listing row
    condition = request.form.get('condition', 'new').strip()
    if condition not in ('new', 'used_6m', 'used_1y', 'used_1y_plus'):
        condition = 'new'

    listing_id = market_db.create_listing(
        seller, title, description, price, category, '',
        original_price=original_price,
        pickup_available=pickup_available,
        delivery_available=delivery_available,
        delivery_fee=delivery_fee,
        condition=condition,
        negotiable=request.form.get('negotiable') in _truthy,
    )
    xp_db.award(seller, 'listing', listing_id)

    # Upload images to R2
    uploaded_keys = []
    try:
        for order, f in enumerate(files):
            if f and f.filename:
                r2_key, r2_url = r2_manager.upload_image(f.stream, f.filename)
                market_db.add_image(listing_id, r2_url, r2_key, order)
                uploaded_keys.append(r2_key)
    except Exception as e:
        # Clean up uploaded images on failure
        for key in uploaded_keys:
            r2_manager.delete_image(key)
        market_db.delete_listing(listing_id, seller)
        return _err('IMAGE_UPLOAD_FAILED', f'Image upload failed: {str(e)}', 500)

    listing = market_db.get_listing(listing_id)

    # Fan out a new-listing event to every signed-in client except the
    # seller themselves, so a sidebar red dot can appear without reloading.
    # The payload is deliberately small; clients that care can fetch detail.
    try:
        from .socketio_instance import socketio, connected_users
        payload = {
            'id':     listing['id'],
            'title':  listing.get('title'),
            'price':  listing.get('price'),
            'seller': listing.get('seller_username') or seller,
        }
        seen = set()
        for u in list(connected_users.values()):
            name = (u or {}).get('username')
            if not name or name == seller or name in seen:
                continue
            seen.add(name)
            socketio.emit('market_listing_new', payload, room=f'user_{name}')
    except Exception:
        # Fan-out is best-effort; a notification failure must not fail the
        # listing creation that just succeeded on disk and in R2.
        pass

    return jsonify({'ok': True, 'listing': listing}), 201


# ── Per-user new-listing count ─────────────────────────────────────────────────

@market_bp.route('/new-count', methods=['GET'])
@login_required
def new_listing_count():
    """Recover the sidebar count from the server watermark; ignore legacy since."""
    me = request.current_user['username']
    mark = market_db.ensure_seen_mark(me, 'market')
    count = market_db.count_new_listings_since(mark, exclude_seller=me, exclusion=_exclusion())
    return jsonify({'ok': True, 'count': count, 'seen_at': mark.isoformat()})


@market_bp.route('/seen', methods=['POST'])
@login_required
def mark_market_seen():
    me = request.current_user['username']
    mark = market_db.touch_seen_mark(me, 'market')
    payload = {'seen_at': mark.isoformat()}
    try:
        from .socketio_instance import socketio
        socketio.emit('market_seen', payload, room=f'user_{me}')
    except Exception:
        # A socket failure must not undo the durable watermark.
        pass
    return jsonify({'ok': True, **payload, 'count': 0})


# ── Home rail (Today's picks / 今日推荐) ────────────────────────────────────────
# Three slots — hot / fresh / rotate — chosen once per (day, seed). Open to
# guests. Same day + same seed returns the same three; a different seed only
# moves the rotate slot. The *choice* is cached in-process for ~5 min so a
# popular home page doesn't repeatedly scan the catalogue. Only slots and ids
# are cached, never listing data: every gunicorn worker has its own copy of
# this dict, so a delete handled by one worker cannot clear the others. Each
# request re-reads the chosen rows instead, and picks again when one of them
# was deleted, sold, reserved, paused or lost its last photo.

_RAIL_CACHE: dict = {}      # (day, seed, exclusions) → (expires_at, [(slot, listing_id)])
_RAIL_CACHE_TTL = 300       # seconds


def _chicago_today() -> str:
    """Local YYYY-MM-DD in America/Chicago, the site's wall-clock day.
    The rail flips with the group's day, not UTC midnight.
    """
    import zoneinfo
    from datetime import datetime
    return datetime.now(zoneinfo.ZoneInfo('America/Chicago')).strftime('%Y-%m-%d')


def _filter_by_listed_range(listings, from_s, to_s):
    """Filter naive-UTC created_at values by inclusive Chicago calendar days."""
    from datetime import date, datetime, time, timedelta, timezone
    from zoneinfo import ZoneInfo

    if from_s is None and to_s is None:
        return listings
    if not from_s or not to_s:
        raise ValueError('Both from and to dates are required (YYYY-MM-DD).')
    try:
        first, last = date.fromisoformat(from_s), date.fromisoformat(to_s)
        if first.isoformat() != from_s or last.isoformat() != to_s:
            raise ValueError
    except ValueError:
        raise ValueError('Dates must be valid calendar dates in YYYY-MM-DD format.') from None
    if first > last:
        raise ValueError('The from date must not be after the to date.')
    chicago = ZoneInfo('America/Chicago')
    try:
        start = datetime.combine(first, time.min, chicago).astimezone(timezone.utc).replace(tzinfo=None)
        end = datetime.combine(last + timedelta(days=1), time.min, chicago).astimezone(timezone.utc).replace(tzinfo=None)
    except OverflowError:
        raise ValueError('The date range is outside the supported calendar.') from None
    return [listing for listing in listings if start <= datetime.fromisoformat(listing['created_at']) < end]


def _rail_choice(seed: int):
    """(day, items): today's three picks for `seed`, from the cached choice
    when it still holds; a fresh pick records its impressions."""
    import time
    day = _chicago_today()

    now = time.time()
    exclusion = _exclusion()
    cache_key = (day, seed, tuple(sorted(exclusion.users)),
                 tuple((kind, tuple(sorted(ids))) for kind, ids in sorted(exclusion.hidden.items())))
    cached = _RAIL_CACHE.get(cache_key)
    if cached and cached[0] > now:
        items = market_db.get_rail_items(cached[1])
        if items is not None:
            return day, items

    items = market_db.pick_rail_items(day, seed=seed, exclusion=exclusion)
    # Record an impression per slot shown today. Idempotent via UNIQUE
    # constraint, so repeated /rail calls on the same day don't inflate it.
    slots = [(it['slot'], it['id']) for it in items]
    try:
        market_db.record_rail_impressions(day, slots)
    except Exception:
        pass

    for key, (expires_at, _) in list(_RAIL_CACHE.items()):
        if expires_at <= now:
            _RAIL_CACHE.pop(key, None)
    _RAIL_CACHE[cache_key] = (now + _RAIL_CACHE_TTL, slots)
    return day, items


@market_bp.route('/rail', methods=['GET'])
@login_optional
def home_rail():
    try:
        seed = int(request.args.get('seed', 0))
    except (TypeError, ValueError):
        seed = 0
    # Clamp seed to a small non-negative range so nobody uses the parameter
    # as a way to iterate the whole catalogue through the rail endpoint.
    seed = max(0, min(seed, 9999))
    day, items = _rail_choice(seed)
    return jsonify({'ok': True, 'day': day, 'seed': seed, 'items': items})


DECK_MAX = 30


@market_bp.route('/rail/deck', methods=['GET'])
@login_optional
def rail_deck():
    """The swipe deck: the rail's three picks (seed 0), then every other
    candidate in the rotate order. Only the three record impressions. What is
    personal (own listings, already saved) is dropped after the selection,
    so nobody's favourites move the shared rotation."""
    day, picks = _rail_choice(0)
    me = request.current_user['username'] if request.current_user else None
    saved = market_db.favorite_ids(me) if me else set()
    items = [it for it in picks if it['seller_username'] != me and it['id'] not in saved]
    items += market_db.rail_deck_rest(day, {it['id'] for it in picks} | saved, _exclusion(), me, DECK_MAX - len(items))
    return jsonify({'ok': True, 'day': day, 'items': items})


# ── Favourites (who saved is private; the count is on the listing) ────────────

@market_bp.route('/listings/<listing_id>/favorite', methods=['PUT'])
@login_required
def add_favorite(listing_id):
    me      = request.current_user['username']
    listing = market_db.get_listing(listing_id)
    if not listing or not _exclusion().allows('listing', listing_id, listing['seller_username']):
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    if listing['status'] not in ('active', 'reserved'):
        return _err('LISTING_UNAVAILABLE', 'Listing is not available.')
    if listing['seller_username'] == me:
        return _err('OWN_LISTING', 'That is your own listing.')
    if not market_db.add_favorite(me, listing_id):
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    return jsonify({'ok': True, 'favorited': True})


@market_bp.route('/listings/<listing_id>/favorite', methods=['DELETE'])
@login_required
def remove_favorite(listing_id):
    market_db.remove_favorite(request.current_user['username'], listing_id)
    return jsonify({'ok': True, 'favorited': False})


@market_bp.route('/favorites', methods=['GET'])
@login_required
def my_favorites():
    me = request.current_user['username']
    rows = market_db.get_favorites(me, exclusion=_exclusion())
    return jsonify({'ok': True, 'listings': [{**_for_viewer(l, me), 'favorited': True} for l in rows]})


# ── Get single listing ────────────────────────────────────────────────────────

def _redact_reserved_for(listing, me):
    """Who a listing is held for is a fact between the seller and that
    buyer. Everyone else keeps the reserved status but not the name."""
    if listing and listing.get('reserved_for') and me not in (listing['seller_username'],
                                                             listing['reserved_for']):
        listing = {**listing, 'reserved_for': None, 'agreed_price': None}
    elif listing and listing.get('reserved_for'):
        listing = {**listing, 'reserved_for_display': market_db.db_display_name(listing['reserved_for'])}
    return listing


def _for_viewer(listing, me):
    """A listing as `me` may read it in a list or a detail. Who it is held
    for is redacted; a sold listing is a track record, not an offer, so
    nobody but the seller gets its contact text. Guests included."""
    listing = _redact_reserved_for(listing, me)
    if listing['status'] == 'sold' and me != listing['seller_username']:
        listing = {**listing, 'contact': ''}
    return listing


@market_bp.route('/listings/<listing_id>', methods=['GET'])
@login_optional
def get_listing(listing_id):
    """Fetch one listing.

    `?track=0` returns fresh data without counting another view. The client
    sends it when this browser session has already been counted, so reopening
    a listing shows current price and status without inflating the counter.
    """
    listing = market_db.get_listing(listing_id)
    if not listing or not _exclusion().allows('listing', listing_id, listing['seller_username']):
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    me = request.current_user['username'] if request.current_user else None
    listing = _for_viewer(listing, me)
    if me and me != listing['seller_username']:
        listing['favorited'] = market_db.is_favorite(me, listing_id)
    if listing['status'] == 'paused':
        # A paused listing is still linked from chat cards and share links.
        # The seller sees the full record; everyone else gets a stub that
        # reveals nothing beyond what the shared card already showed
        # (title, price) so the client can render a "paused" placeholder
        # instead of a 404. No view is counted while paused.
        if me != listing['seller_username']:
            stub = {k: listing.get(k) for k in ('id', 'title', 'price', 'status',
                                                 'seller_username')}
            stub['seller_display_name'] = listing.get('seller_display')
            return jsonify({'ok': True, 'listing': stub})
        return jsonify({'ok': True, 'listing': listing})
    if request.args.get('track') != '0':
        market_db.increment_view_count(listing_id)
        listing['view_count'] += 1   # reflect the increment in this response
    return jsonify({'ok': True, 'listing': listing})


# ── Edit listing (seller only) ────────────────────────────────────────────────

@market_bp.route('/listings/<listing_id>', methods=['PUT'])
@login_required
def update_listing(listing_id):
    seller = request.current_user['username']
    allow_any = request.current_user.get('role') == 'horizon'
    data   = request.get_json() or {}

    try:
        fields = _validate_listing_fields(data, partial=True)
    except ValueError as exc:
        return _field_err(exc)

    if content_blocked('\n'.join(str(fields.get(key, '')) for key in ('title', 'description'))):
        return _err('CONTENT_BLOCKED', 'Content is not allowed.', 422)

    if 'condition' in data:
        cond = str(data['condition']).strip()
        if cond not in ('new', 'used_6m', 'used_1y', 'used_1y_plus'):
            return _err('INVALID_CONDITION', 'Invalid condition.')
        fields['condition'] = cond
    if 'delivery_type' in data:
        dt = str(data['delivery_type']).strip()
        if dt in ('pickup', 'delivery', 'both'):
            fields['delivery_type'] = dt
    if 'pickup_available' in data:
        fields['pickup_available'] = bool(data['pickup_available'])
    if 'delivery_available' in data:
        fields['delivery_available'] = bool(data['delivery_available'])

    ok = market_db.update_listing(listing_id, seller, allow_any=allow_any, **fields)
    if not ok:
        return _err('LISTING_NOT_FOUND', 'Listing not found or permission denied.', 404)

    listing = market_db.get_listing(listing_id)
    if fields.get('negotiable') is False:
        _close_listing_offers(listing_id, seller, 'listing_fixed', listing)
    return jsonify({'ok': True, 'listing': listing})


# ── Listing photos (seller only) ──────────────────────────────────────────────
# Photos used to be fixed at creation: changing one meant delete + repost,
# which lost the listing id, its share link and its view count. These two
# routes edit the photo set in place and leave the listing row alone.

@market_bp.route('/listings/<listing_id>/images', methods=['POST'])
@login_required
def add_listing_images(listing_id):
    seller = request.current_user['username']
    allow_any = request.current_user.get('role') == 'horizon'
    files = [f for f in request.files.getlist('images') if f and f.filename]
    if not files:
        return _err('NO_IMAGES', 'Attach at least one photo.')

    # Ownership and room first, then every file, before anything is uploaded.
    room = market_db.listing_image_room(listing_id, seller, MAX_IMAGES, allow_any=allow_any)
    if room is None:
        return _err('LISTING_NOT_FOUND', 'Listing not found or permission denied.', 404)
    if len(files) > room:
        return _err('TOO_MANY_IMAGES', f'Maximum {MAX_IMAGES} images allowed.', max=MAX_IMAGES)
    for f in files:
        problem = _check_image(f)
        if problem:
            code, message, params = problem
            return _err(code, message, 400, **params)

    uploaded = []
    try:
        for f in files:
            r2_key, r2_url = r2_manager.upload_image(f.stream, f.filename)
            uploaded.append((r2_url, r2_key))
        market_db.append_listing_images(listing_id, seller, uploaded, MAX_IMAGES, allow_any=allow_any)
    except Exception as exc:
        # Whatever failed, the bucket must not keep photos no row points at.
        for _url, key in uploaded:
            r2_manager.delete_image(key)
        if isinstance(exc, LookupError):
            return _err('LISTING_NOT_FOUND', 'Listing not found or permission denied.', 404)
        if isinstance(exc, ValueError):
            return _err('TOO_MANY_IMAGES', f'Maximum {MAX_IMAGES} images allowed.', max=MAX_IMAGES)
        return _err('IMAGE_UPLOAD_FAILED', f'Image upload failed: {exc}', 500)

    return jsonify({'ok': True, 'listing': market_db.get_listing(listing_id)})


@market_bp.route('/listings/<listing_id>/images/<image_id>', methods=['DELETE'])
@login_required
def delete_listing_image(listing_id, image_id):
    seller = request.current_user['username']
    allow_any = request.current_user.get('role') == 'horizon'
    if market_db.listing_image_room(listing_id, seller, MAX_IMAGES, allow_any=allow_any) is None:
        return _err('LISTING_NOT_FOUND', 'Listing not found or permission denied.', 404)
    r2_key = market_db.remove_listing_image(listing_id, image_id, seller, allow_any=allow_any)
    if r2_key is None:
        return _err('IMAGE_NOT_FOUND', 'Photo not found on this listing.', 404)
    # Best-effort, like listing delete: the row is gone either way and an
    # orphaned object costs less than a photo the seller cannot remove.
    r2_manager.delete_image(r2_key)
    return jsonify({'ok': True, 'listing': market_db.get_listing(listing_id)})


# ── Delete listing (seller only) ──────────────────────────────────────────────

@market_bp.route('/listings/<listing_id>', methods=['DELETE'])
@login_required
def delete_listing(listing_id):
    me       = request.current_user['username']
    is_admin = user_manager.check_permission(me, 'admin')
    ok, err, status, code = _delete_one(listing_id, me, allow_any=is_admin)
    if not ok:
        return _err(code, err, status)
    return jsonify({'ok': True})


def _delete_one(listing_id: str, me: str, allow_any: bool = False):
    """Delete one listing and its R2 images. Returns (ok, error, http_status, code).
    Shared by the single DELETE route and the bulk endpoint so the ownership
    rule lives in one place."""
    listing = market_db.get_listing(listing_id)
    r2_keys = market_db.delete_listing(listing_id, me, allow_any=allow_any)
    if r2_keys is None:
        return False, 'Listing not found or permission denied.', 404, 'LISTING_NOT_FOUND'
    _close_listing_offers(listing_id, me, 'listing_unavailable', listing)
    # Remove images from R2 (best-effort)
    for key in r2_keys:
        r2_manager.delete_image(key)
    return True, None, 200, None


# ── Mark as sold (seller only) ────────────────────────────────────────────────

@market_bp.route('/listings/<listing_id>/sold', methods=['POST'])
@login_required
def mark_sold(listing_id):
    """Mark a listing sold. Optional `buyer` in the JSON body opens a deal
    so the two sides can rate each other.

    Buyer resolution: an explicit `buyer` string wins; an explicit
    `buyer: null` means the seller chose to skip the deal; when the key is
    absent and the listing was reserved for someone, that person is the
    buyer and the deal opens without asking again.
    """
    seller = request.current_user['username']
    before = market_db.get_listing(listing_id)
    if not before or before['seller_username'] != seller:
        return _err('LISTING_NOT_FOUND', 'Listing not found or permission denied.', 404)
    ok = market_db.mark_sold(listing_id, seller)
    if not ok:
        return _err('SOLD_NOT_ALLOWED', 'Only active or reserved listings can be marked sold.')

    _close_listing_offers(listing_id, seller, 'listing_unavailable', before)
    body = request.get_json(silent=True) or {}
    if 'buyer' in body:
        buyer = (body.get('buyer') or '').strip() or None
    else:
        buyer = (before or {}).get('reserved_for') or None
    deal = None
    if buyer and buyer != seller and market_db.db_get_user(buyer):
        deal = market_db.create_deal(listing_id, seller, buyer)
        if deal:
            # A completed trade pays both sides. Keyed on the listing, not the
            # deal: mark_sold can be repeated and would mint a fresh deal id
            # each time, and one item must not be a +30 button.
            xp_db.award(seller, 'deal', listing_id)
            xp_db.award(buyer,  'deal', listing_id)
            # Held for this buyer at an accepted offer: show the price they agreed on.
            price = before.get('agreed_price') if before.get('reserved_for') == buyer else None
            _notify_deal(deal, 'sold', _listing_card(before, seller, buyer, price, deal_id=deal['id']),
                         f"{market_db.db_display_name(seller) or 'Someone'} marked \"{before['title']}\" as sold to you",
                         'Open the chat to leave a review.')
    return jsonify({'ok': True, 'deal': deal})


def _listing_card(listing, seller, buyer, price=None, **extra):
    """What a reserved / sold chat card shows of the listing."""
    return {'listing_id': listing['id'], 'title': listing['title'],
            'price': listing.get('price') if price is None else price,
            'thumb': (listing.get('images') or [{}])[0].get('url'),
            'buyer': buyer, 'seller': seller, **extra}


def _notify_deal(deal, kind, payload, title, body, sender=None):
    """A deal opened, was reviewed by `sender` or was called off (by the seller):
    both sides re-read their pending reviews, and the pair's chat gets the card
    (nothing between blocked people)."""
    from .socketio_instance import socketio
    seller, buyer = deal['seller'], deal['buyer']
    for username in (seller, buyer):
        socketio.emit('deal_review_pending', {'deal_id': deal['id'], 'listing_id': deal['listing_id'],
                                              'seller': seller, 'buyer': buyer}, room=f'user_{username}')
    sender = sender or seller
    other = seller if sender == buyer else buyer
    if other not in _exclusion().users:
        _send_market_card(kind, sender, seller, buyer, payload)
        _push_other_party(sender, other, title, body, f"market-deal-{deal['id']}")


def _notify_review(deal_id, me):
    """Tell the other side in chat that `me` reviewed, and never what the review
    says: it stays blind until both did (market_db._review_visible)."""
    deal    = market_db.get_deal(deal_id)
    listing = market_db.get_listing(deal['listing_id'])
    if not listing:
        return
    both = deal['status'] == 'rated'
    card = _listing_card(listing, deal['seller'], deal['buyer'], deal_id=deal_id, both=both)
    del card['price']        # the agreed price may have been another one
    _notify_deal(deal, 'reviewed', card,
                 f"{market_db.db_display_name(me) or 'Someone'} reviewed your deal on \"{listing['title']}\"",
                 'You have both left a review.' if both else 'Open the chat to leave yours.', sender=me)


# ── Deals: candidate buyers / review / pending ─────────────────────────────

@market_bp.route('/listings/<listing_id>/buyers', methods=['GET'])
@login_required
def list_candidate_buyers(listing_id):
    """Who the seller might be selling this to. Everyone who DM'd the seller
    about this listing; falls back to the seller's friends when empty.
    """
    me = request.current_user['username']
    listing = market_db.get_listing(listing_id)
    if not listing:
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    if listing['seller_username'] != me:
        return _err('SELLER_ONLY', 'Only the seller can view this.', 403)
    buyers = market_db.get_candidate_buyers(me, listing_id)
    # The person the item is held for leads the list so the picker can
    # preselect them even when they never DM'd about this exact listing.
    held_for = listing.get('reserved_for')
    if held_for and held_for != me:
        buyers = [b for b in buyers if b['username'] != held_for]
        u = market_db.db_get_user(held_for)
        if u:
            buyers.insert(0, {'username': held_for,
                              'display_name': u.get('display_name') or held_for,
                              'avatar_url': u.get('avatar_url'),
                              'reason': 'reserved'})
    return jsonify({'ok': True, 'buyers': buyers, 'reserved_for': held_for})


@market_bp.route('/deals/<deal_id>/review', methods=['POST'])
@login_required
def post_deal_review(deal_id):
    """Buyer or seller posts their rating. Duplicate returns 409."""
    me   = request.current_user['username']
    body = request.get_json(silent=True) or {}
    try:
        rating = int(body.get('rating'))
    except (TypeError, ValueError):
        return _err('RATING_INVALID', 'rating must be an integer 1–5.')
    tags = body.get('tags') or []
    note = body.get('note') or ''
    review, err = market_db.post_review(deal_id, me, rating, tags, note)
    if err == 'not_found':
        return _err('DEAL_NOT_FOUND', 'Deal not found.', 404)
    if err == 'not_party':
        return _err('NOT_DEAL_PARTY', 'Only the buyer or seller can review.', 403)
    if err == 'duplicate':
        return _err('ALREADY_REVIEWED', 'You have already reviewed this deal.', 409)
    if err == 'bad_rating':
        return _err('RATING_RANGE', 'Rating must be between 1 and 5.')
    if err == 'bad_tag':
        return _err('BAD_TAG', 'One of the tags is not allowed.')
    # Settle XP only for reviews that are now visible (both sides submitted or
    # blind window passed). award_review_xp is idempotent via UNIQUE index so
    # the loop is safe on retries.
    for rv in market_db.revealed_reviews_for_deal(deal_id):
        xp_db.award_review_xp(rv['to_user'], rv['rating'], rv['deal_id'])
    # The author still earns their own +10 for writing the review. This is
    # paid immediately, not at reveal: it is not a signal of the other side.
    xp_db.award(me, 'review', deal_id)
    try:
        _notify_review(deal_id, me)
    except Exception:
        pass        # best-effort: the review itself is saved
    return jsonify({'ok': True, 'review': review}), 201


@market_bp.route('/deals/pending', methods=['GET'])
@login_required
def list_pending_deals():
    me = request.current_user['username']
    return jsonify({'ok': True, 'deals': market_db.get_pending_deals_for(me)})


# ── Restore sold listing (seller only) ───────────────────────────────────────

@market_bp.route('/listings/<listing_id>/restore', methods=['POST'])
@login_required
def restore_listing(listing_id):
    """Back on the shelf. An unfinished deal is called off, and its buyer is told."""
    seller = request.current_user['username']
    deal   = market_db.get_open_deal(listing_id)
    ok     = market_db.restore_listing(listing_id, seller)
    if not ok:
        return _err('RESTORE_NOT_ALLOWED', 'Listing not found, not sold, or permission denied.', 404)
    listing = market_db.get_listing(listing_id)
    if deal:
        _notify_deal(deal, 'sold_update',
                     {'deal_id': deal['id'], 'listing_id': listing_id, 'title': listing['title'], 'status': 'cancelled'},
                     f"{market_db.db_display_name(seller) or 'Someone'} called off the sale of \"{listing['title']}\"",
                     'The item is for sale again.')
    return jsonify({'ok': True, 'listing': listing})


# ── Pause / relist (seller only) ─────────────────────────────────────────────
# "Not selling this right now" without deleting or marking sold: paused rows
# leave Browse and the public profile but stay in My Listings so the seller can
# relist them later with one click.

def _pause_one(listing_id: str, seller: str):
    """active -> paused for the seller's own listing.
    Returns (listing_or_None, error, http_status, code). Reserved is
    deliberately not pausable: release the reservation first so the would-be
    buyer is told."""
    listing = market_db.get_listing(listing_id)
    if not listing or listing['seller_username'] != seller:
        return None, 'Listing not found or permission denied.', 404, 'LISTING_NOT_FOUND'
    if listing['status'] != 'active':
        return None, 'Only active listings can be paused.', 400, 'PAUSE_NOT_ALLOWED'
    if not market_db.pause_listing(listing_id, seller):
        return None, 'Could not pause the listing.', 400, 'PAUSE_FAILED'
    _close_listing_offers(listing_id, seller, 'listing_unavailable', listing)
    return market_db.get_listing(listing_id), None, 200, None


def _unpause_one(listing_id: str, seller: str):
    """paused -> active for the seller's own listing.
    Returns (listing_or_None, error, http_status, code)."""
    listing = market_db.get_listing(listing_id)
    if not listing or listing['seller_username'] != seller:
        return None, 'Listing not found or permission denied.', 404, 'LISTING_NOT_FOUND'
    if listing['status'] != 'paused':
        return None, 'Listing is not paused.', 400, 'NOT_PAUSED'
    if not market_db.unpause_listing(listing_id, seller):
        return None, 'Could not relist the listing.', 400, 'RELIST_FAILED'
    return market_db.get_listing(listing_id), None, 200, None


@market_bp.route('/listings/<listing_id>/pause', methods=['POST'])
@login_required
def pause_listing_route(listing_id):
    seller = request.current_user['username']
    listing, err, status, code = _pause_one(listing_id, seller)
    if err:
        return _err(code, err, status)
    return jsonify({'ok': True, 'listing': listing})


@market_bp.route('/listings/<listing_id>/unpause', methods=['POST'])
@login_required
def unpause_listing_route(listing_id):
    seller = request.current_user['username']
    listing, err, status, code = _unpause_one(listing_id, seller)
    if err:
        return _err(code, err, status)
    return jsonify({'ok': True, 'listing': listing})


# ── Bulk pause / relist / delete (seller only) ───────────────────────────────
# One request for the My Listings multi-select. Each id goes through the SAME
# per-item helper the single routes use, so the rules (own listing only,
# reserved can't be paused, only paused can be relisted) cannot drift apart.
# Items that fail are reported in `skipped` with the reason; the request as a
# whole still succeeds unless the body itself is malformed.

BULK_MAX_IDS = 100
_BULK_ACTIONS = ('pause', 'unpause', 'delete')


@market_bp.route('/listings/bulk', methods=['POST'])
@login_required
def bulk_listings_route():
    me     = request.current_user['username']
    body   = request.get_json(silent=True) or {}
    action = body.get('action')
    ids    = body.get('ids')
    if action not in _BULK_ACTIONS:
        return _err('BULK_ACTION_INVALID', f'action must be one of {", ".join(_BULK_ACTIONS)}.',
                    actions=', '.join(_BULK_ACTIONS))
    if not isinstance(ids, list) or not ids:
        return _err('BULK_IDS_REQUIRED', 'ids must be a non-empty list.')
    if len(ids) > BULK_MAX_IDS:
        return _err('BULK_TOO_MANY', f'At most {BULK_MAX_IDS} ids per request.', max=BULK_MAX_IDS)
    if not all(isinstance(i, str) and i for i in ids):
        return _err('BULK_IDS_TYPE', 'ids must be strings.')

    done, skipped, listings = [], [], []
    seen = set()
    for lid in ids:
        if lid in seen:
            continue
        seen.add(lid)
        if action == 'delete':
            # Bulk delete is the seller's own shelf only — no admin override
            # here, so a mis-click can't wipe somebody else's items.
            ok, err, _, code = _delete_one(lid, me, allow_any=False)
            listing = None
        else:
            fn = _pause_one if action == 'pause' else _unpause_one
            listing, err, _, code = fn(lid, me)
            ok = err is None
        if ok:
            done.append(lid)
            if listing:
                listings.append(listing)
        else:
            # `status` lets the client group the summary ("1 skipped (reserved)")
            # without parsing the human-readable reason. Someone else's listing
            # is reported as not_found, never as its real status.
            row = market_db.get_listing(lid)
            st  = row['status'] if row and row['seller_username'] == me else 'not_found'
            skipped.append({'id': lid, 'reason': err, 'status': st, 'code': code})
    # `ok` is the list of ids that went through (per the agreed contract);
    # `done` is the same list under a name that can't be mistaken for a flag.
    return jsonify({'ok': done, 'done': done, 'skipped': skipped, 'listings': listings})


# ── My listings ───────────────────────────────────────────────────────────────

@market_bp.route('/my', methods=['GET'])
@login_required
def my_listings():
    seller   = request.current_user['username']
    listings = market_db.get_my_listings(seller)
    return jsonify({'ok': True, 'listings': listings})


# ── Exports of the current user's active listings: share card (PNG), catalogue (PDF) ──

def _export_selection(me):
    """(active listings to export, chosen ids or None, error response or None).

    Both exports go to strangers, so only the caller's own status='active'
    rows ever qualify. `?ids=a,b,c` narrows that set to the listings picked in
    My Listings; the filter runs here again, so an id that belongs to someone
    else, is not active or does not exist is simply left out. More than
    BULK_MAX_IDS ids is refused like the bulk route. Without `ids` every
    active listing is exported, as before."""
    active = [l for l in _visible(market_db.get_my_listings(me['username']), 'listing',
                                 'seller_username') if l['status'] == 'active']
    raw = request.args.get('ids')
    ids = None
    if raw is not None:
        ids = list(dict.fromkeys(i for i in (part.strip() for part in raw.split(',')) if i))
        if len(ids) > BULK_MAX_IDS:
            return [], ids, _err('BULK_TOO_MANY', f'At most {BULK_MAX_IDS} ids per request.', max=BULK_MAX_IDS)
        wanted = set(ids)
        active = [l for l in active if str(l['id']) in wanted]
    if not active:
        return [], ids, _err('NO_ACTIVE_LISTINGS', 'No active listings to export.', 400)
    return active, ids, None


def _export_lang(me):
    lang = request.args.get('lang') or me.get('lang') or 'en'
    return lang if lang in ('zh', 'en') else 'en'


@market_bp.route('/export-card.png', methods=['GET'])
@login_required
def export_card_png():
    """The seller's active listings drawn into one shareable PNG (840 px wide).

    `?lang=zh|en` picks the wording; the default is the user's saved
    language, then English. Paused, reserved, sold and removed rows never
    appear: the card goes to strangers. 400 when there is nothing active.
    Optional `?ids=` exports only the chosen listings (see _export_selection).
    The finished PNG is cached for 60 s per user + language + listing
    revision (see export_card.cache_key), so Download then Share does not
    draw twice.
    """
    me = request.current_user
    lang = _export_lang(me)
    active, _, error = _export_selection(me)
    if error:
        return error
    categories = {c['slug']: c for c in market_db.get_categories(active_only=False)}
    png = export_card.export_card_png(active, me['username'], lang, categories)
    return Response(png, mimetype='image/png', headers={
        'Cache-Control': 'private, no-store',
        'Content-Disposition': f'inline; filename="arch-bay-listings-{_chicago_today()}.png"',
        'X-Export-Count': str(len(active)),
    })


EXPORT_CONTACT_KEYS = ('address', 'phone', 'wechat')


def _export_contact_values(me):
    """What each contact tick would print on the PDF cover, from the caller's
    own profile; '' when nothing is saved. The address is the street line,
    the second line and the postal code, joined."""
    def field(key):
        return str(me.get(key) or '').strip()
    return {
        'address': ', '.join(part for part in (field('address'), field('address2'), field('postal_code')) if part),
        'phone': field('phone'),
        'wechat': field('wechat'),
    }


def _export_contacts(me):
    """The contact details that go on the cover: only the ones named in
    `?contacts=address,phone,wechat` and only when the profile has them. With
    no `contacts` parameter the answer is empty, so nothing is printed unless
    the seller ticked it for this export."""
    ticked = {part.strip() for part in (request.args.get('contacts') or '').split(',')}
    values = _export_contact_values(me)
    return {key: values[key] for key in EXPORT_CONTACT_KEYS if key in ticked and values[key]}


def _export_display_name(me):
    return str(me.get('display_name') or '').strip()


def _content_disposition(filename, fallback):
    """`inline` with the real (possibly Chinese) name in RFC 5987 form and an
    ASCII name for anything that cannot read it."""
    from urllib.parse import quote
    return f"inline; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename, safe='')}"


@market_bp.route('/export-options', methods=['GET'])
@login_required
def export_options():
    """What the export dialog needs before it asks for the PDF: the default
    file name (`<display name>_<Chicago date>_二手listing.pdf`, the username
    when the display name is empty) and, for each contact detail that can go
    on the cover, whether the caller has saved one and what it says. The
    values are the caller's own profile, sent only to them."""
    me = request.current_user
    lang = _export_lang(me)
    values = _export_contact_values(me)
    return jsonify({
        'ok': True,
        'filename': export_pdf.default_filename(_export_display_name(me), me['username'], _chicago_today(), lang),
        'contacts': {key: {'available': bool(values[key]), 'value': values[key]} for key in EXPORT_CONTACT_KEYS},
    })


@market_bp.route('/export-listings.pdf', methods=['GET'])
@login_required
def export_listings_pdf():
    """The seller's active listings as a PDF (US Letter, real text): a cover
    with their display name, a profile link and thumbnails, then one page per
    listing with its photos, whole title and description, price, original
    price, negotiable, category, condition, delivery and a button that opens
    the listing.

    Same selection rules as the share card (`?lang=`, optional `?ids=`), 400
    NO_ACTIVE_LISTINGS when nothing qualifies. `?contacts=address,phone,wechat`
    puts those profile details on the cover; without it none are printed.
    `?filename=` names the download (/ \\ : * ? " < > | removed; empty means the
    default `<display name>_<Chicago date>_二手listing.pdf`). Built on the
    server by export_pdf.py; cached 60 s per user + language + day + chosen
    ids + display name + ticked contact details + listing revision.
    X-Export-Pages and X-Export-Count tell the dialog what it got;
    X-Export-Photos-Missing is the number of photos that could not be loaded
    in time (0 normally). The listing's contact text, view count and
    reservation never go into the file.
    """
    me = request.current_user
    lang = _export_lang(me)
    active, ids, error = _export_selection(me)
    if error:
        return error
    categories = {c['slug']: c for c in market_db.get_categories(active_only=False)}
    today = _chicago_today()
    display_name = _export_display_name(me)
    result = export_pdf.export_pdf(active, me['username'], lang, categories, display_name=display_name,
                                   contacts=_export_contacts(me), date=today, ids=ids)
    filename = export_pdf.safe_filename(request.args.get('filename'),
                                        export_pdf.default_filename(display_name, me['username'], today, lang))
    return Response(result['pdf'], mimetype='application/pdf', headers={
        'Cache-Control': 'private, no-store',
        'Content-Disposition': _content_disposition(filename, f'arch-bay-listings-{today}.pdf'),
        'X-Export-Pages': str(result['pages']),
        'X-Export-Count': str(result['count']),
        'X-Export-Photos-Missing': str(result.get('missing') or 0),
    })


# ── Admin: one display board per category, zipped ─────────────────────────────

@market_bp.route('/admin/export-collection', methods=['GET'])
@login_required
def export_collection_zip():
    """Horizon only: every active listing, grouped by category, drawn as one
    1080 px promotion board per non-empty category (export_collection.py) and
    returned as a ZIP of `<slug>.png`, named `market-<YYYY-MM-DD>.zip`.

    `?lang=zh|en` picks the category wording as on the share card. 403 for
    any other role (admin included), 400 when nothing is active. Optional
    `from`/`to` (YYYY-MM-DD) filter listing dates by inclusive Chicago days.
    Boards show photo, title and price only: no seller, views or listing dates.
    """
    me = request.current_user
    if me.get('role') != 'horizon':
        return _err('HORIZON_REQUIRED', 'Horizon role required.', 403)
    lang = request.args.get('lang') or me.get('lang') or 'en'
    if lang not in ('zh', 'en'):
        lang = 'en'
    from_s, to_s = request.args.get('from'), request.args.get('to')
    active = [l for l in market_db.get_all_listings(status='active') if l['status'] == 'active']
    try:
        active = _filter_by_listed_range(active, from_s, to_s)
    except ValueError as exc:
        return _err('INVALID_DATE_RANGE', str(exc), 400)
    if not active:
        return _err('NO_ACTIVE_LISTINGS', 'No active listings to export.', 400)
    categories = {c['slug']: c for c in market_db.get_categories(active_only=False)}
    today = _chicago_today()
    filename_date = f'{from_s}_{to_s}' if from_s is not None else today
    boards = export_collection.export_boards(active, lang, categories, date=today)
    return Response(export_collection.build_zip(boards), mimetype='application/zip', headers={
        'Cache-Control': 'private, no-store',
        'Content-Disposition': f'attachment; filename="market-{filename_date}.zip"',
    })


# ── Listings on a user's public page ──────────────────────────────────────────

@market_bp.route('/user/<username>', methods=['GET'])
@login_optional
def user_listings(username):
    """Listings for /u/<username>, which renders for guests too.

    Returns active, reserved and sold rows (active/reserved first, sold last,
    newest first within each group); paused and removed are never listed.
    Sold rows are a track record, not an offer, so their contact text is
    withheld; who a reserved item is held for is redacted unless the viewer
    is the seller or that buyer.
    """
    me = request.current_user['username'] if request.current_user else None
    rows = _visible(market_db.get_profile_listings_by_user(username), 'listing', 'seller_username')
    return jsonify({'ok': True, 'listings': [_for_viewer(l, me) for l in rows]})


@market_bp.route('/listings/<listing_id>/click', methods=['POST'])
@login_optional
def record_listing_click(listing_id):
    data = request.get_json(silent=True)
    source = data.get('source') if isinstance(data, dict) else None
    username = request.current_user['username'] if request.current_user else None
    counted = market_db.record_click(listing_id, username, source, request.remote_addr or '')
    return jsonify({'ok': True, 'counted': counted})


@market_bp.route('/listings/<listing_id>/funnel', methods=['GET'])
@login_required
def listing_funnel(listing_id):
    """
    - **impression**:rail 曝光,`COUNT(*) FROM rail_impressions WHERE listing_id=?`。Browse 列表滚过不算。
    - **click**:详情页模态 mount 一次。登录 (user, listing, source) 10 分钟内一次,未登录 (ip, listing) 60 秒内一次。
    - **contact**:在 listing 的买卖双方 DM 室里出现过 `[sys:interest]` 系统 bubble,其 payload 的 `listing_id` 等于该 listing。实现:`SELECT COUNT(DISTINCT username) FROM message WHERE content LIKE '[sys:interest]%' AND content LIKE '%"listing_id":"<id>"%'`。**Codex 先 grep 确认 message 内容真实 prefix 格式**。

    Verified storage: private_chat_messages, sender (not message.username).
    send_interest_route uses json.dumps with spaces; aggregation parses its JSON.
    unique_clicks counts distinct non-null usernames. Rates are capped at 1.
    """
    listing = market_db.get_listing(listing_id)
    if not listing:
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    user = request.current_user
    if listing['seller_username'] != user['username'] and user.get('role') not in {'admin', 'horizon'}:
        return _err('FORBIDDEN', 'Forbidden.', 403)
    return jsonify({'ok': True, **market_db.get_funnel(listing_id)})


@market_bp.route('/my/funnel', methods=['GET'])
@login_required
def my_funnels():
    return jsonify({'ok': True, 'funnels': market_db.get_my_funnels(request.current_user['username'])})


# ── Interest + Reserved (merged Message / I-want-this flow) ─────────────────
# Reach-out and I-want-this were two buttons for the same intent. They are
# now one: /interest posts a chat system bubble (seller sees the title and
# price inline) and the Market card drops the buyer back into the chat.
# Reserved is a seller-controlled flag independent of any buyer action.

@market_bp.route('/listings/<listing_id>/interest', methods=['POST'])
@login_required
def send_interest_route(listing_id):
    """Buyer expresses interest in a listing by posting a system bubble in
    the chat with the seller. The listing's state does not change.
    """
    me      = request.current_user['username']
    listing = market_db.get_listing(listing_id)
    if not listing or listing['status'] not in ('active', 'reserved'):
        return _err('LISTING_UNAVAILABLE', 'Listing is not available.')
    if listing['seller_username'] == me:
        return _err('OWN_LISTING', 'That is your own listing.')
    if listing['seller_username'] in _exclusion().users:
        return _err('BLOCKED', 'Interaction unavailable.', 403)

    import json as _json
    payload = {
        'listing_id': listing['id'],
        'title': listing['title'],
        'price': listing.get('price'),
        'status': 'pending',
    }
    content = f"[sys:interest]{_json.dumps(payload, ensure_ascii=False)}"
    ua, ub   = market_db._friend_pair(me, listing['seller_username'])
    room_key = f'{ua}:{ub}'
    msg      = market_db.save_chat_message(room_key, me, content)

    from .socketio_instance import socketio
    socketio.emit('chat_message', msg, room=f"user_{me}")
    socketio.emit('chat_message', msg, room=f"user_{listing['seller_username']}")

    # Web Push to the seller only if they are not currently connected
    # (shared across workers via online_registry). Fire-and-forget, so a
    # slow push service can never block this HTTP response.
    from Backend.Controller import online_registry
    from Backend.Controller.friends_socket import _schedule_push
    if not online_registry.is_online(listing['seller_username']):
        _schedule_push(listing['seller_username'], {
            'title': f"{market_db.db_display_name(me) or 'Someone'} is interested",
            'body':  listing.get('title') or 'New message about your listing',
            'url':   f"/market/listings/{listing['id']}",
            'tag':   f"market-interest-{listing['id']}",
        }, sender=me)

    return jsonify({'ok': True, 'message': msg,
                    'seller_username': listing['seller_username']}), 201


@market_bp.route('/listings/<listing_id>/share', methods=['POST'])
@login_required
def share_listing_route(listing_id):
    """The seller puts one of their listings for sale in the chat with `to`.
    Like any message it may go to whoever can be written to, friend or not."""
    me      = request.current_user['username']
    listing = market_db.get_listing(listing_id)
    if not listing or not _exclusion().allows('listing', listing_id, listing['seller_username']):
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    if listing['seller_username'] != me:
        return _err('SELLER_ONLY', 'Only the seller can share this listing.', 403)
    if listing['status'] != 'active':
        return _err('LISTING_UNAVAILABLE', 'Listing is not available.')

    body = request.get_json(silent=True)
    to   = body.get('to') if isinstance(body, dict) else None
    if not isinstance(to, str) or to == me or not market_db.db_get_user(to):
        return _err('USER_NOT_FOUND', 'That user does not exist.')
    if to in _exclusion().users:
        return _err('BLOCKED', 'Interaction unavailable.', 403)

    msg = _send_market_card('listing', me, me, to, _listing_card(listing, me, to))
    _push_other_party(me, to, f"{market_db.db_display_name(me) or 'Someone'} shared a listing",
                      listing['title'], f"market-share-{listing['id']}")
    return jsonify({'ok': True, 'message': msg}), 201


@market_bp.route('/listings/<listing_id>/reserve', methods=['PUT'])
@login_required
def reserve_listing_route(listing_id):
    """Seller marks a listing reserved so other buyers see it is held.

    Optional JSON body `{buyer: <username>}` names who it is held for
    (the chat "Reserve for them" action). With a buyer the listing remembers
    them for mark_sold, and a `[sys:reserved]` card lands in the pair's chat
    so the buyer sees it where the conversation already is. Without a buyer
    this is the plain flag it always was.
    """
    me      = request.current_user['username']
    listing = market_db.get_listing(listing_id)
    if not listing:
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    if listing['seller_username'] != me:
        return _err('SELLER_ONLY', 'Only the seller can reserve.', 403)
    if listing['status'] not in ('active', 'reserved'):
        return _err('RESERVE_NOT_ALLOWED', 'Only active listings can be reserved.')

    body  = request.get_json(silent=True) or {}
    buyer = body.get('buyer')
    buyer = buyer.strip() if isinstance(buyer, str) else None
    if buyer:
        if buyer == me:
            return _err('RESERVE_SELF', "You can't reserve your own listing for yourself.")
        if not market_db.db_get_user(buyer):
            return _err('USER_NOT_FOUND', 'That user does not exist.')
    else:
        # Plain re-reserve keeps whoever it was already held for.
        buyer = listing.get('reserved_for') or None

    if buyer and buyer in _exclusion().users:
        return _err('BLOCKED', 'Interaction unavailable.', 403)
    already_for = listing.get('reserved_for') if listing['status'] == 'reserved' else None
    updated = market_db.set_listing_status(listing_id, 'reserved', reserved_for=buyer)

    # Tell the buyer in chat, once per (listing, buyer): re-saving the same
    # hold must not spam the thread with a second card.
    if buyer and buyer != already_for:
        _send_market_card('reserved', me, me, buyer, _listing_card(listing, me, buyer))
        _push_other_party(me, buyer,
                          f"{market_db.db_display_name(me) or 'Someone'} reserved \"{listing['title']}\" for you",
                          'Open the chat to arrange pickup or delivery.', f"market-reserved-{listing['id']}")
    return jsonify({'ok': True, 'listing': updated})


@market_bp.route('/listings/<listing_id>/unreserve', methods=['PUT'])
@login_required
def unreserve_listing_route(listing_id):
    """Seller releases a reserved listing back to active."""
    me      = request.current_user['username']
    listing = market_db.get_listing(listing_id)
    if not listing:
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    if listing['seller_username'] != me:
        return _err('SELLER_ONLY', 'Only the seller can unreserve.', 403)
    if listing['status'] != 'reserved':
        return _err('NOT_RESERVED', 'Listing is not reserved.')
    updated = market_db.set_listing_status(listing_id, 'active')
    return jsonify({'ok': True, 'listing': updated})


# ── Wanted (求购) ────────────────────────────────────────────────────────────
# Reverse of a listing: the buyer posts what they're looking for, sellers see
# it in Market's Wanted tab and DM the buyer directly (not through intents —
# a wanted post has no listing to reserve, and the two sides' roles are
# swapped). When the buyer finds what they wanted, they mark it fulfilled.

def _parse_price(raw):
    raw = (raw or '').strip() if isinstance(raw, str) else raw
    if raw in (None, ''):
        return None
    try:
        v = float(raw)
        return v if v >= 0 else None
    except (ValueError, TypeError):
        return None


def _parse_wanted_body(body: dict) -> tuple[dict, str | None, str | None]:
    """Return (clean_fields, error_msg, error_code). Both are None on success."""
    title       = (body.get('title') or '').strip()
    description = (body.get('description') or '').strip()
    category    = (body.get('category') or 'other').strip()
    contact     = (body.get('contact') or '').strip()
    condition   = (body.get('condition') or 'any').strip()

    if not title:
        return {}, 'Title is required.', 'TITLE_REQUIRED'
    if not description:
        return {}, 'Description is required.', 'DESCRIPTION_REQUIRED'
    if not market_db.category_slug_valid(category):
        return {}, 'Invalid category.', 'INVALID_CATEGORY'
    if condition not in ('any', 'new', 'used'):
        condition = 'any'

    price_min = _parse_price(body.get('price_min'))
    price_max = _parse_price(body.get('price_max'))
    if price_min is not None and price_max is not None and price_min > price_max:
        return {}, 'Minimum price cannot exceed maximum.', 'PRICE_RANGE'

    return {
        'title': title[:100], 'description': description, 'category': category,
        'contact': contact[:200], 'price_min': price_min, 'price_max': price_max,
        'condition': condition,
    }, None, None


@market_bp.route('/wanted', methods=['GET'])
@login_optional
def list_wanted():
    """The Wanted feed — open posts, newest first. Optional ?category= filter.
    Open to guests like /listings, so the Market tab works without login."""
    category = request.args.get('category') or None
    return jsonify({'ok': True, 'items': _visible(market_db.list_wanted(category), 'wanted', 'buyer')})


@market_bp.route('/wanted', methods=['POST'])
@login_required
def create_wanted():
    """Buyer posts a wanted item."""
    body = request.get_json(silent=True) or {}
    fields, err, code = _parse_wanted_body(body)
    if err:
        return _err(code, err)
    me = request.current_user['username']
    wid = market_db.create_wanted(buyer=me, **fields)
    return jsonify({'ok': True, 'item': market_db.get_wanted(wid)}), 201


@market_bp.route('/wanted/mine', methods=['GET'])
@login_required
def my_wanted():
    """Everything the caller has ever posted (open / fulfilled / removed)."""
    me = request.current_user['username']
    return jsonify({'ok': True, 'items': market_db.list_my_wanted(me)})


@market_bp.route('/wanted/<wanted_id>', methods=['GET'])
@login_optional
def get_wanted(wanted_id):
    item = market_db.get_wanted(wanted_id)
    if not item or not _exclusion().allows('wanted', wanted_id, item['buyer']):
        return _err('WANTED_NOT_FOUND', 'Wanted post not found.', 404)
    return jsonify({'ok': True, 'item': item})


@market_bp.route('/wanted/<wanted_id>', methods=['PUT'])
@login_required
def update_wanted(wanted_id):
    body = request.get_json(silent=True) or {}
    fields, err, code = _parse_wanted_body(body)
    if err:
        return _err(code, err)
    me = request.current_user['username']
    if not market_db.update_wanted(wanted_id, me, **fields):
        return _err('WANTED_NOT_FOUND', 'Not yours, or no longer exists.', 404)
    return jsonify({'ok': True, 'item': market_db.get_wanted(wanted_id)})


@market_bp.route('/wanted/<wanted_id>/fulfilled', methods=['POST'])
@login_required
def mark_wanted_fulfilled(wanted_id):
    """Buyer found what they wanted. Post falls out of the open feed."""
    me = request.current_user['username']
    if not market_db.fulfill_wanted(wanted_id, me):
        return _err('WANTED_NOT_OPEN', 'Not yours, or already fulfilled.')
    return jsonify({'ok': True, 'item': market_db.get_wanted(wanted_id)})


@market_bp.route('/wanted/<wanted_id>/reopen', methods=['POST'])
@login_required
def reopen_wanted_route(wanted_id):
    """Undo a fulfill — put the wanted post back in the open feed."""
    me = request.current_user['username']
    if not market_db.reopen_wanted(wanted_id, me):
        return _err('WANTED_NOT_FULFILLED', 'Not yours, or not fulfilled.')
    return jsonify({'ok': True, 'item': market_db.get_wanted(wanted_id)})


@market_bp.route('/wanted/<wanted_id>', methods=['DELETE'])
@login_required
def delete_wanted(wanted_id):
    me = request.current_user['username']
    if not market_db.delete_wanted(wanted_id, me):
        return _err('WANTED_NOT_FOUND', 'Not yours, or no longer exists.', 404)
    return jsonify({'ok': True})


# ── AI: Fill with AI (vision autofill) ───────────────────────────────────────
# Reads one listing photo and returns a draft of title / description /
# category / price hint. The seller still sees every field and can edit
# before posting — the model is a typist, not an auctioneer.

_AUTOFILL_MAX_IMAGE_BYTES = 5 * 1024 * 1024
_AUTOFILL_ALLOWED_MIMES = {'image/jpeg', 'image/png', 'image/webp'}


@market_bp.route('/autofill', methods=['POST'])
@login_required
@ai_consent_required
def autofill_listing_route():
    """Read one photo, return a listing draft. Imports kept lazy so a missing
    AI config does not break the Market blueprint at startup."""
    import base64
    import os
    from Backend.Service.ai import ai, today_key

    me   = request.current_user['username']
    role = request.current_user.get('role')

    file = request.files.get('image')
    if not file:
        return _err('IMAGE_REQUIRED', 'Attach an image first.')

    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in {'.jpg', '.jpeg', '.png', '.webp'}:
        return _err('AUTOFILL_IMAGE_TYPE', 'JPEG, PNG or WEBP only.')
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    if size > _AUTOFILL_MAX_IMAGE_BYTES:
        return _err('IMAGE_TOO_LARGE', 'Image exceeds 5 MB limit.', name=file.filename or '', max=5)

    raw = file.read()
    mime = 'image/png' if ext == '.png' else ('image/webp' if ext == '.webp' else 'image/jpeg')
    data_url = f'data:{mime};base64,{base64.b64encode(raw).decode("ascii")}'

    result = ai.run(
        feature='listing_autofill',
        user=me,
        role=role,
        quota_key=f'user:{me}:listing_autofill:{today_key()}',
        payload={'image_data_url': data_url},
    )

    if not result.ok:
        status = {'quota': 429, 'global_cap': 503, 'disabled': 503, 'config': 503}.get(result.error_kind, 502)
        return jsonify({
            'ok': False,
            'error': result.error,
            'error_kind': result.error_kind,
            'retryable': result.error_kind in ('timeout', 'provider', 'rate_limit'),
        }), status

    # Parse worked: draft is in result.data. If not (schema drift), surface
    # raw text so the seller can at least see what the model said.
    if result.data and result.data.get('error') == 'not_a_product':
        return _err('NOT_A_PRODUCT', 'This photo does not look like a product.')

    return jsonify({'ok': True, 'draft': result.data or {}, 'raw': result.text})


# ── Sublets (转租) ────────────────────────────────────────────────────────────
# Short-term apartment rentals. Separate table/model from listings; same image
# upload pipeline (R2, up to MAX_IMAGES), owner-only mutations, open feed
# auto-hides past end_date.

_SUBLET_LAYOUTS   = {'studio', '1b1b', '2b1b', '2b2b', '3b2b', '3b3b', '4b2b', 'other'}
_SUBLET_FURNISHED = {'yes', 'no', 'partial'}
_HOUSING_TYPES    = {'sublet', 'landlord'}
_LEASE_MONTHS_MIN, _LEASE_MONTHS_MAX = 1, 60


def _parse_sublet_date(raw):
    """Accept 'YYYY-MM-DD' (with optional time); reject everything else."""
    from datetime import date, datetime as _dt
    if not raw:
        return None
    raw = str(raw).strip()
    if not raw:
        return None
    # 'YYYY-MM-DD' is what <input type=date> sends; some clients may send ISO datetime.
    try:
        return _dt.fromisoformat(raw).date()
    except ValueError:
        try:
            return _dt.strptime(raw, '%Y-%m-%d').date()
        except ValueError:
            return None


def _parse_sublet_form(form, files):
    """Return (clean_fields, error_msg). error_msg is None on success."""
    apartment   = (form.get('apartment') or '').strip()
    area        = (form.get('area') or '').strip()
    description = (form.get('description') or '').strip()
    contact     = (form.get('contact') or '').strip()
    layout      = (form.get('layout') or 'other').strip()
    furnished   = (form.get('furnished') or 'no').strip()
    # Default to 'sublet' so legacy clients that don't send the field keep
    # working exactly as before.
    listing_type = (form.get('listing_type') or 'sublet').strip()

    if listing_type not in _HOUSING_TYPES:
        return {}, '房源类型不合法。'

    if not apartment:
        return {}, '公寓名称不能为空。'
    if len(apartment) > 80:
        return {}, '公寓名称不能超过 80 个字。'

    try:
        rent = float(form.get('rent') or '')
    except (TypeError, ValueError):
        return {}, '月租金额必须是数字。'
    if rent <= 0:
        return {}, '月租金额必须大于 0。'

    start_date = _parse_sublet_date(form.get('start_date'))
    end_date   = _parse_sublet_date(form.get('end_date'))
    if not start_date:
        return {}, '请填写合法的开始日期。'
    if listing_type == 'sublet':
        if not end_date:
            return {}, '请填写合法的结束日期。'
        if start_date > end_date:
            return {}, '结束日期不能早于开始日期。'
    else:
        if end_date is not None and start_date > end_date:
            return {}, '结束日期不能早于开始日期。'

    # Optional lease_months applies to landlord listings; sublets ignore it.
    lease_months = None
    raw_months = (form.get('lease_months') or '').strip()
    if raw_months and listing_type == 'landlord':
        try:
            lease_months = int(raw_months)
        except (TypeError, ValueError):
            return {}, '租期月数必须是整数。'
        if not (_LEASE_MONTHS_MIN <= lease_months <= _LEASE_MONTHS_MAX):
            return {}, f'租期月数应在 {_LEASE_MONTHS_MIN}-{_LEASE_MONTHS_MAX} 之间。'

    if layout not in _SUBLET_LAYOUTS:
        return {}, '房型值不合法。'
    if furnished not in _SUBLET_FURNISHED:
        return {}, '是否带家具的值不合法。'

    if files is not None and len(files) > MAX_IMAGES:
        return {}, f'最多只能上传 {MAX_IMAGES} 张图片。'

    return {
        'listing_type': listing_type,
        'apartment':   apartment[:80],
        'rent':        rent,
        'start_date':  start_date,
        'end_date':    end_date,
        'lease_months': lease_months,
        'layout':      layout,
        'area':        area[:100],
        'furnished':   furnished,
        'description': description,
        'contact':     contact[:200],
    }, None


@market_bp.route('/sublets', methods=['GET'])
@login_optional
def list_sublets_route():
    """Public feed: open sublets whose end_date has not already passed."""
    return jsonify({'ok': True, 'items': _visible(market_db.list_sublets(), 'sublet', 'owner_username')})


@market_bp.route('/sublets/mine', methods=['GET'])
@login_required
def my_sublets_route():
    me = request.current_user['username']
    return jsonify({'ok': True, 'items': market_db.list_my_sublets(me)})


@market_bp.route('/sublets/<sublet_id>', methods=['GET'])
@login_optional
def get_sublet_route(sublet_id):
    item = market_db.get_sublet(sublet_id)
    if not item or not _exclusion().allows('sublet', sublet_id, item['owner_username']):
        return jsonify({'ok': False, 'error': '转租信息不存在。'}), 404
    return jsonify({'ok': True, 'item': item})


@market_bp.route('/sublets', methods=['POST'])
@login_required
def create_sublet_route():
    me = request.current_user['username']
    files = request.files.getlist('images')
    fields, err = _parse_sublet_form(request.form, files)
    if err:
        return jsonify({'ok': False, 'error': err}), 400

    for f in files:
        if f and f.filename:
            v_err = _validate_image(f)
            if v_err:
                return jsonify({'ok': False, 'error': v_err}), 400

    try:
        sublet_id = market_db.create_sublet(owner=me, **fields)
    except ValueError as exc:
        return jsonify({'ok': False, 'error': f'发布失败。({exc.args[0]})'}), 400

    uploaded_keys = []
    try:
        for order, f in enumerate(files):
            if f and f.filename:
                r2_key, r2_url = r2_manager.upload_image(f.stream, f.filename, prefix='sublets')
                market_db.add_sublet_image(sublet_id, r2_url, r2_key, order)
                uploaded_keys.append(r2_key)
    except Exception as e:
        for key in uploaded_keys:
            r2_manager.delete_image(key)
        market_db.remove_sublet(sublet_id, me)
        return jsonify({'ok': False, 'error': f'图片上传失败: {str(e)}'}), 500

    return jsonify({'ok': True, 'item': market_db.get_sublet(sublet_id)}), 201


@market_bp.route('/sublets/<sublet_id>', methods=['PUT'])
@login_required
def update_sublet_route(sublet_id):
    me = request.current_user['username']
    existing = market_db.get_sublet(sublet_id)
    if not existing:
        return jsonify({'ok': False, 'error': '转租信息不存在。'}), 404
    if existing['owner_username'] != me:
        return jsonify({'ok': False, 'error': '只有发布者可以编辑。'}), 403

    files = request.files.getlist('images')
    # On edit, images are additive when supplied; empty = keep existing set.
    existing_image_count = len(existing.get('images') or [])
    new_files = [f for f in files if f and f.filename]
    if existing_image_count + len(new_files) > MAX_IMAGES:
        return jsonify({'ok': False, 'error': f'最多只能上传 {MAX_IMAGES} 张图片。'}), 400

    fields, err = _parse_sublet_form(request.form, new_files)
    if err:
        return jsonify({'ok': False, 'error': err}), 400

    for f in new_files:
        v_err = _validate_image(f)
        if v_err:
            return jsonify({'ok': False, 'error': v_err}), 400

    try:
        ok = market_db.update_sublet(sublet_id, me, **fields)
    except ValueError as exc:
        return jsonify({'ok': False, 'error': f'编辑失败。({exc.args[0]})'}), 400
    if not ok:
        return jsonify({'ok': False, 'error': '编辑失败。'}), 400

    if new_files:
        try:
            for i, f in enumerate(new_files):
                r2_key, r2_url = r2_manager.upload_image(f.stream, f.filename, prefix='sublets')
                market_db.add_sublet_image(sublet_id, r2_url, r2_key, existing_image_count + i)
        except Exception as e:
            return jsonify({'ok': False, 'error': f'图片上传失败: {str(e)}'}), 500

    return jsonify({'ok': True, 'item': market_db.get_sublet(sublet_id)})


@market_bp.route('/sublets/<sublet_id>', methods=['DELETE'])
@login_required
def delete_sublet_route(sublet_id):
    me = request.current_user['username']
    r2_keys = market_db.remove_sublet(sublet_id, me)
    if r2_keys is None:
        return jsonify({'ok': False, 'error': '转租信息不存在或没有权限。'}), 404
    for key in r2_keys:
        r2_manager.delete_image(key)
    return jsonify({'ok': True})


@market_bp.route('/sublets/<sublet_id>/taken', methods=['POST'])
@login_required
def mark_sublet_taken_route(sublet_id):
    me = request.current_user['username']
    if not market_db.mark_sublet_taken(sublet_id, me):
        return jsonify({'ok': False, 'error': '转租信息不存在、已标记,或没有权限。'}), 400
    return jsonify({'ok': True, 'item': market_db.get_sublet(sublet_id)})


@market_bp.route('/sublets/<sublet_id>/reopen', methods=['POST'])
@login_required
def reopen_sublet_route(sublet_id):
    me = request.current_user['username']
    if not market_db.reopen_sublet(sublet_id, me):
        return jsonify({'ok': False, 'error': '转租信息不存在，或当前不是已转出状态。'}), 400
    return jsonify({'ok': True, 'item': market_db.get_sublet(sublet_id)})


# ── Meetup proposal ───────────────────────────────────────────────────────────
#
# Lifecycle: pending -> accepted | declined; pending/accepted -> cancelled
# (either party) or superseded (a newer proposal for the same listing + pair).
# Every transition is a chat card: [sys:meetup] for a new time,
# [sys:meetup_update] for a status change, each one saved to the room and
# emitted to both parties so both chats fold the latest state in.

def _send_meetup_card(kind: str, sender: str, seller: str, buyer: str, payload: dict) -> dict:
    """Save a [sys:<kind>] card to the pair's room and emit it to both users."""
    from Backend.Controller.moderation_db import blocked_pairs
    if buyer in blocked_pairs(seller):
        from .socketio_instance import socketio
        socketio.emit('chat_error', {'code': 'BLOCKED', 'message': 'Messaging unavailable.'},
                      room=f'user_{sender}')
        return None
    import json as _json
    content = f"[sys:{kind}]{_json.dumps(payload, ensure_ascii=False)}"
    ua, ub   = market_db._friend_pair(seller, buyer)
    msg = market_db.save_chat_message(f'{ua}:{ub}', sender, content)
    from .socketio_instance import socketio
    socketio.emit('chat_message', msg, room=f'user_{seller}')
    socketio.emit('chat_message', msg, room=f'user_{buyer}')
    return msg


def _meetup_update_payload(meetup: dict, status: str, actor: str, title: str, **extra) -> dict:
    return {
        'meetup_id':   meetup['id'],
        'listing_id':  meetup['listing_id'],
        'title':       title or '',
        'at':          meetup['at'],
        'proposed_by': meetup['proposed_by'],
        'seller':      meetup['seller'],
        'buyer':       meetup['buyer'],
        'status':      status,
        'responder':   actor,
        **extra,
    }


def _push_other_party(me: str, other: str, title: str, body: str, tag: str) -> None:
    """Web Push the other participant when they are not connected."""
    from Backend.Controller.online_registry import is_online
    from Backend.Controller.moderation_db import blocked_pairs
    from Backend.Controller.friends_socket import _schedule_push
    if other in blocked_pairs(me) or is_online(other):
        return
    _schedule_push(other, {'title': title, 'body': body, 'url': f'/friends?with={me}', 'tag': tag}, sender=me)


@market_bp.route('/meetup', methods=['POST'])
@login_required
def propose_meetup():
    """Propose a meetup time for a listing chat. Emits [sys:meetup] to both parties."""
    from datetime import datetime, timezone, timedelta

    me   = request.current_user['username']
    body = request.get_json(silent=True) or {}

    listing_id = (body.get('listing_id') or '').strip()
    at_str     = (body.get('at') or '').strip()
    if not listing_id or not at_str:
        return _err('MEETUP_FIELDS_REQUIRED', 'listing_id and at are required.')

    listing = market_db.get_listing(listing_id)
    if not listing:
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)

    seller = listing['seller_username']
    # Determine the buyer (the other party).
    if me == seller:
        buyer_username = (body.get('buyer') or '').strip()
        if not buyer_username:
            return _err('MEETUP_BUYER_REQUIRED', 'buyer is required when proposing as seller.')
        if not market_db.db_get_user(buyer_username):
            return _err('BUYER_NOT_FOUND', 'Buyer not found.')
    else:
        buyer_username = me

    other = buyer_username if me == seller else seller
    if other in _exclusion().users:
        return _err('BLOCKED', 'Interaction unavailable.', 403)

    try:
        at_dt = datetime.fromisoformat(at_str.replace('Z', '+00:00'))
        if at_dt.tzinfo is not None:
            at_utc = at_dt.astimezone(timezone.utc).replace(tzinfo=None)
        else:
            at_utc = at_dt
    except (ValueError, TypeError):
        return _err('MEETUP_TIME_INVALID', 'at must be an ISO datetime.')

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    if at_utc <= now_utc:
        return _err('MEETUP_TIME_PAST', 'Meetup time must be in the future.')
    if at_utc > now_utc + timedelta(days=market_db.MAX_MEETUP_DAYS):
        return _err('MEETUP_TOO_FAR', f'Meetup must be within {market_db.MAX_MEETUP_DAYS} days.',
                    days=market_db.MAX_MEETUP_DAYS)

    # One live meetup per listing + pair: a new time replaces whatever was on
    # the table (an accepted slot, or a pending one the other side never
    # answered). The old row is kept as `superseded` for the agenda history.
    superseded = market_db.supersede_live_meetups(listing_id, seller, buyer_username)
    meetup = market_db.create_meetup(listing_id, seller, buyer_username, me, at_utc)
    for old in superseded:
        _send_meetup_card('meetup_update', me, seller, buyer_username,
                          _meetup_update_payload(old, 'superseded', me, listing['title'],
                                                 replaced_by=meetup['id']))

    # Build the [sys:meetup] chat card and fan it out to both parties.
    proposer_user = market_db.db_get_user(me)
    payload = {
        'meetup_id':  meetup['id'],
        'listing_id': listing_id,
        'title':      listing['title'],
        'at':         meetup['at'],
        'proposed_by': me,
        'proposed_by_name': (proposer_user or {}).get('display_name') or me,
        'seller': seller,
        'buyer':  buyer_username,
        'status': 'pending',
    }
    if superseded:
        payload['replaces'] = [o['id'] for o in superseded]
    msg = _send_meetup_card('meetup', me, seller, buyer_username, payload)

    other   = buyer_username if me == seller else seller
    display = (proposer_user or {}).get('display_name') or me
    verb    = 'proposed a new meetup time' if superseded else 'proposed a meetup'
    _push_other_party(me, other, f'{display} {verb}', listing['title'], f'meetup-propose-{meetup["id"]}')

    return jsonify({'ok': True, 'meetup': meetup, 'superseded': superseded, 'message': msg}), 201


@market_bp.route('/meetup/<meetup_id>/respond', methods=['POST'])
@login_required
def respond_meetup(meetup_id):
    """Accept or decline a meetup proposal. Only the non-proposer can respond."""
    me     = request.current_user['username']
    body   = request.get_json(silent=True) or {}
    action = (body.get('action') or '').strip()
    if action not in ('accept', 'decline'):
        return _err('MEETUP_ACTION_INVALID', 'action must be accept or decline.')

    meetup = market_db.get_meetup(meetup_id)
    if not meetup:
        return _err('MEETUP_NOT_FOUND', 'Meetup not found.', 404)
    if me not in (meetup['seller'], meetup['buyer']):
        return _err('NOT_PARTICIPANT', 'Not a participant.', 403)
    if me == meetup['proposed_by']:
        return _err('MEETUP_SELF_RESPOND', 'Only the other party can respond.')
    if meetup['status'] != 'pending':
        return _err('MEETUP_NOT_PENDING', 'Meetup is no longer pending.', 409)

    new_status = 'accepted' if action == 'accept' else 'declined'
    listing = market_db.get_listing(meetup['listing_id'])
    title   = (listing or {}).get('title', '')

    # Accepting while an older accepted slot still stands: the newer time
    # wins and the old one is retired, same as a fresh proposal would do.
    if new_status == 'accepted':
        other = meetup['buyer'] if me == meetup['seller'] else meetup['seller']
        if other in _exclusion().users:
            return _err('BLOCKED', 'Interaction unavailable.', 403)
        for old in market_db.supersede_live_meetups(meetup['listing_id'], meetup['seller'], meetup['buyer'],
                                                    exclude_id=meetup_id, statuses=('accepted',)):
            _send_meetup_card('meetup_update', me, meetup['seller'], meetup['buyer'],
                              _meetup_update_payload(old, 'superseded', me, title, replaced_by=meetup_id))

    updated = market_db.update_meetup_status(meetup_id, new_status)

    # Emit a [sys:meetup_update] card so both clients reflect the new status.
    _send_meetup_card('meetup_update', me, meetup['seller'], meetup['buyer'],
                      _meetup_update_payload(meetup, new_status, me, title))

    responder_user = market_db.db_get_user(me)
    display = (responder_user or {}).get('display_name') or me
    verb = 'accepted' if action == 'accept' else 'declined'
    _push_other_party(me, meetup['proposed_by'], f'{display} {verb} the meetup', title,
                      f'meetup-respond-{meetup_id}')

    return jsonify({'ok': True, 'meetup': updated})


@market_bp.route('/meetup/<meetup_id>/cancel', methods=['POST'])
@login_required
def cancel_meetup(meetup_id):
    """Either participant calls off a pending or accepted meetup.

    The proposer withdrawing their own pending offer goes through here too.
    A row that is already declined, cancelled or superseded answers 409: there
    is nothing left to cancel, and the client should refresh its view.
    """
    me     = request.current_user['username']
    meetup = market_db.get_meetup(meetup_id)
    if not meetup:
        return _err('MEETUP_NOT_FOUND', 'Meetup not found.', 404)
    if me not in (meetup['seller'], meetup['buyer']):
        return _err('NOT_PARTICIPANT', 'Not a participant.', 403)
    if meetup['status'] not in market_db.MEETUP_LIVE_STATUSES:
        return _err('MEETUP_ALREADY', f"Meetup is already {meetup['status']}.", 409, status=meetup['status'])

    was     = meetup['status']
    updated = market_db.cancel_meetup(meetup_id)
    if not updated:   # lost a race with another transition
        return _err('MEETUP_NOT_ACTIVE', 'Meetup is no longer active.', 409)

    listing = market_db.get_listing(meetup['listing_id'])
    title   = (listing or {}).get('title', '')
    _send_meetup_card('meetup_update', me, meetup['seller'], meetup['buyer'],
                      _meetup_update_payload(meetup, 'cancelled', me, title, was=was))

    other = meetup['buyer'] if me == meetup['seller'] else meetup['seller']
    actor = market_db.db_get_user(me)
    display = (actor or {}).get('display_name') or me
    verb = 'withdrew the meetup proposal' if was == 'pending' else 'cancelled the meetup'
    _push_other_party(me, other, f'{display} {verb}', title, f'meetup-cancel-{meetup_id}')

    return jsonify({'ok': True, 'meetup': updated})


def _ics_escape(value: str) -> str:
    """RFC 5545 text escaping: backslash, semicolon, comma, newline."""
    return (str(value or '')
            .replace('\\', '\\\\')
            .replace(';', '\\;')
            .replace(',', '\\,')
            .replace('\n', '\\n'))


@market_bp.route('/meetup/<meetup_id>.ics', methods=['GET'])
@login_required
def meetup_ics(meetup_id):
    """Download an .ics file for an accepted meetup. Works on iOS."""
    from datetime import datetime, timezone, timedelta
    from flask import make_response

    me     = request.current_user['username']
    meetup = market_db.get_meetup(meetup_id)
    if not meetup:
        return _err('MEETUP_NOT_FOUND', 'Meetup not found.', 404)
    if me not in (meetup['seller'], meetup['buyer']):
        return _err('NOT_PARTICIPANT', 'Not a participant.', 403)
    if meetup['status'] != 'accepted':
        return _err('MEETUP_NOT_ACCEPTED', 'Meetup has not been accepted.')

    listing = market_db.get_listing(meetup['listing_id']) or {}
    title   = listing.get('title', 'Meetup')
    other   = meetup['buyer'] if me == meetup['seller'] else meetup['seller']
    summary = f"Meetup: {title} with {other}"
    desc    = f"Arch Bay meetup for listing: {title}\\nParticipants: {meetup['seller']} and {meetup['buyer']}"

    # Stored as naive UTC ISO ("YYYY-MM-DDTHH:MM:SS"). RFC 5545 needs the
    # T separator; stripping it made the event unimportable.
    start = datetime.fromisoformat(meetup['at'].replace('Z', ''))
    at_str = start.strftime('%Y%m%dT%H%M%S')
    end   = start + timedelta(minutes=30)
    end_str = end.strftime('%Y%m%dT%H%M%SZ')
    now_str = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')

    ics = (
        'BEGIN:VCALENDAR\r\n'
        'VERSION:2.0\r\n'
        'PRODID:-//Arch Bay//Meetup//EN\r\n'
        'BEGIN:VEVENT\r\n'
        f'UID:{meetup_id}@archbay\r\n'
        f'DTSTAMP:{now_str}\r\n'
        f'DTSTART:{at_str}Z\r\n'
        f'DTEND:{end_str}\r\n'
        f'SUMMARY:{_ics_escape(summary)}\r\n'
        f'DESCRIPTION:{_ics_escape(desc)}\r\n'
        'BEGIN:VALARM\r\n'
        'TRIGGER:-PT30M\r\n'
        'ACTION:DISPLAY\r\n'
        'DESCRIPTION:Meetup reminder\r\n'
        'END:VALARM\r\n'
        'END:VEVENT\r\n'
        'END:VCALENDAR\r\n'
    )
    resp = make_response(ics)
    resp.headers['Content-Type'] = 'text/calendar; charset=utf-8'
    resp.headers['Content-Disposition'] = f'attachment; filename="meetup-{meetup_id[:8]}.ics"'
    return resp


@market_bp.route('/meetup/upcoming', methods=['GET'])
@login_required
def upcoming_meetups():
    """Upcoming accepted meetups for the current user."""
    me = request.current_user['username']
    return jsonify({'ok': True, 'meetups': market_db.get_upcoming_meetups_for_user(me)})


@market_bp.route('/meetups/mine', methods=['GET'])
@login_required
def my_meetups():
    """Every meetup I am part of, any status, for the Market → Meetup agenda.

    Rows carry listing_title and other_user; pending first, then newest time
    first. Only the caller's own rows: the agenda is personal, not a feed.
    """
    me = request.current_user['username']
    return jsonify({'ok': True, 'meetups': market_db.get_meetups_for_user(me)})


@market_bp.route('/meetups/delete', methods=['POST'])
@login_required
def delete_meetup_history():
    body = request.get_json(silent=True)
    ids = body.get('ids') if isinstance(body, dict) else None
    if (not isinstance(ids, list) or not ids or len(ids) > 200
            or not all(isinstance(mid, str) and mid.strip() for mid in ids)):
        return _err('MEETUP_IDS_INVALID', 'ids must be a non-empty list of at most 200 strings.', max=200)
    return jsonify(market_db.delete_history_meetups(ids, request.current_user['username']))


# ── Price offers ─────────────────────────────────────────────────────────────
def _send_market_card(kind, sender, seller, buyer, payload):
    # Keep the meetup name for the existing AST test harness for one release.
    return _send_meetup_card(kind, sender, seller, buyer, payload)


def _offer_payload(offer, listing=None):
    listing = listing or market_db.get_listing(offer['listing_id']) or {}
    return {**offer, 'offer_id': offer['id'], 'title': listing.get('title') or '',
            'listing_status': listing.get('status') or 'removed',
            'seller_display': market_db.db_display_name(offer['seller']),
            'buyer_display': market_db.db_display_name(offer['buyer'])}


def _notify_offer_update(offer, actor, listing=None):
    payload = _offer_payload(offer, listing)
    msg = _send_market_card('offer_update', actor, offer['seller'], offer['buyer'], payload)
    name = market_db.db_display_name(actor) or 'Someone'
    status = offer['status']
    if status == 'superseded':
        return msg
    if status == 'withdrawn':
        other, title, tag = offer['seller'], f'{name} withdrew their offer', f"offer-withdraw-{offer['id']}"
    elif offer.get('decline_reason') in ('listing_fixed', 'listing_unavailable', 'other_accepted'):
        other, title, tag = offer['buyer'], f"Your offer on {payload['title']} is closed", f"offer-respond-{offer['id']}"
    else:
        other, title, tag = offer['buyer'], f'{name} {status} your offer', f"offer-respond-{offer['id']}"
    # System closures still open the seller's conversation even for admin edits.
    sender = offer['buyer'] if status == 'withdrawn' else offer['seller']
    _push_other_party(sender, other, title, f"{payload['title']} · {offer['amount']:.2f}", tag)
    return msg


def _close_listing_offers(listing_id, actor, reason, listing=None):
    for offer in market_db.decline_pending_offers(listing_id, reason):
        _notify_offer_update(offer, offer['seller'], listing)


@market_bp.route('/listings/<listing_id>/offers', methods=['POST'])
@login_required
def propose_offer(listing_id):
    me = request.current_user['username']
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return _err('OFFER_AMOUNT_INVALID', 'Enter a positive amount.')
    listing = market_db.get_listing(listing_id)
    if listing and listing['seller_username'] in _exclusion().users:
        return _err('BLOCKED', 'Interaction unavailable.', 403)
    message = data.get('message')
    if isinstance(message, str) and content_blocked(message):
        return _err('CONTENT_BLOCKED', 'Content is not allowed.', 422)
    try:
        offer = market_db.create_offer(listing_id, None, me, data.get('amount'), message)
    except market_db.OfferError as exc:
        return _err(exc.code, str(exc), exc.http_status, **exc.params)
    superseded = offer.pop('superseded', [])
    for old in superseded:
        _notify_offer_update(old, me)
    payload = _offer_payload(offer)
    msg = _send_market_card('offer', me, offer['seller'], me, payload)
    name = market_db.db_display_name(me) or 'Someone'
    _push_other_party(me, offer['seller'], f"{name} offered {offer['amount']:.2f}", payload['title'], f"offer-{offer['id']}")
    return jsonify({'ok': True, 'offer': offer, 'message': msg}), 201


@market_bp.route('/offers/<offer_id>/respond', methods=['POST'])
@login_required
def respond_offer(offer_id):
    me = request.current_user['username']
    data = request.get_json(silent=True) or {}
    action = data.get('action') if isinstance(data, dict) else None
    if action not in ('accept', 'decline'):
        return _err('INVALID_ACTION', 'Action must be accept or decline.')
    existing = market_db.get_offer(offer_id)
    if existing and me in (existing['seller'], existing['buyer']):
        other = existing['buyer'] if me == existing['seller'] else existing['seller']
        if other in _exclusion().users:
            return _err('BLOCKED', 'Interaction unavailable.', 403)
    try:
        if action == 'accept':
            offer, listing, declined = market_db.accept_offer(offer_id, me)
        else:
            offer = market_db.set_offer_status(offer_id, 'declined', 'seller', actor=me)
            listing, declined = market_db.get_listing(offer['listing_id']), []
    except market_db.OfferError as exc:
        return _err(exc.code, str(exc), exc.http_status, **exc.params)
    _notify_offer_update(offer, me, listing)
    for other in declined:
        _notify_offer_update(other, me, listing)
    return jsonify({'ok': True, 'offer': offer, 'listing': listing, 'declined': [o['id'] for o in declined]})


@market_bp.route('/offers/<offer_id>/withdraw', methods=['POST'])
@login_required
def withdraw_offer(offer_id):
    me = request.current_user['username']
    try:
        offer = market_db.set_offer_status(offer_id, 'withdrawn', actor=me)
    except market_db.OfferError as exc:
        return _err(exc.code, str(exc), exc.http_status, **exc.params)
    _notify_offer_update(offer, me)
    return jsonify({'ok': True, 'offer': offer})


@market_bp.route('/offers/mine', methods=['GET'])
@login_required
def my_offers():
    return jsonify({'ok': True, 'offers': market_db.get_offers_for_user(
        request.current_user['username'], request.args.get('role', 'all'))})


@market_bp.route('/listings/<listing_id>/offers', methods=['GET'])
@login_required
def listing_offers(listing_id):
    listing = market_db.get_listing(listing_id)
    if not listing:
        return _err('LISTING_NOT_FOUND', 'Listing not found.', 404)
    if listing['seller_username'] != request.current_user['username']:
        return _err('SELLER_ONLY', 'Only the seller can view these offers.', 403)
    return jsonify({'ok': True, 'offers': market_db.get_offers_for_listing(listing_id)})
