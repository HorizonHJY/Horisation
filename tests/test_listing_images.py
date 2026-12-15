"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_listing_images.py -v

Editing a listing's photos in place (2026-12-09). Before this, changing a
photo meant delete + repost, which lost the listing id, its share link and
its view count.

  POST   /api/market/listings/<id>/images              append, seller only
  DELETE /api/market/listings/<id>/images/<image_id>   remove one, seller only

Rules under test: ownership (404 LISTING_NOT_FOUND for anyone else, nothing
uploaded), the 3-photo ceiling counted against what the listing already has
(400 TOO_MANY_IMAGES before any upload), file type / size through the shared
check_image (400 IMAGE_TYPE / IMAGE_TOO_LARGE), an empty request (400
NO_IMAGES), a photo that is not on the listing (404 IMAGE_NOT_FOUND), R2
cleanup when the DB step fails after the upload, best-effort R2 delete on
remove, and that the listing id and view_count survive every edit.

R2 is a fake recorder in every test; the real module is only used for
check_image, which needs no credentials.
"""
import ast
from functools import wraps
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db, r2_manager


ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
MAX_IMAGES = 3


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


class FakeR2:
    """Records uploads and deletes; `fail_upload_at` makes the n-th upload raise."""
    def __init__(self):
        self.uploads, self.deletes = [], []
        self.fail_upload_at = None
        self.delete_ok = True
        self.check_image = r2_manager.check_image

    def upload_image(self, stream, filename, prefix='listings'):
        n = len(self.uploads) + 1
        if self.fail_upload_at == n:
            raise RuntimeError('bucket down')
        key = f'{prefix}/fake/{n}-{filename}'
        self.uploads.append(key)
        return key, f'https://cdn.test/{key}'

    def delete_image(self, key):
        self.deletes.append(key)
        return self.delete_ok


class ListingImagesTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        patcher = patch.object(db, 'Session', self.sessions)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.dispose)
        for name in ('seller', 'other'):
            db.db_create_user(name, 'secret-password', 'user', email='x@example.test', display_name=name.title())
        self.r2 = FakeR2()
        manager = SimpleNamespace(validate_session=lambda token: db.db_get_user(token))
        self.scope = dict(__name__='Backend.Controller.listing_image_test_routes', __package__='Backend.Controller',
                          wraps=wraps, session=session, request=request, jsonify=jsonify,
                          user_manager=manager, market_db=db, r2_manager=self.r2,
                          _check_image=self.r2.check_image, MAX_IMAGES=MAX_IMAGES,
                          market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], self.scope)
        _lift('market_controller.py', ['_err', 'add_listing_images', 'delete_listing_image'], self.scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(self.scope['market_bp'])
        self.client = app.test_client()
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm')
        with self.sessions() as s:
            s.query(db.Listing).filter_by(id=self.lid).update({'view_count': 7})
            s.commit()

    # ── helpers ─────────────────────────────────────────────────────────────
    def as_user(self, username):
        with self.client.session_transaction() as s:
            s['session_token'] = username

    def seed_images(self, n):
        return [db.add_image(self.lid, f'https://cdn.test/old/{i}.jpg', f'listings/old/{i}.jpg', i) for i in range(n)]

    def post_images(self, *names, size=10):
        data = {'images': [(BytesIO(b'x' * size), name) for name in names]}
        return self.client.post(f'/api/market/listings/{self.lid}/images', data=data,
                                content_type='multipart/form-data')

    def listing(self):
        return db.get_listing(self.lid)

    def assertCoded(self, resp, status, code):
        body = resp.get_json()
        self.assertEqual(resp.status_code, status, body)
        self.assertFalse(body['ok'])
        self.assertEqual(body['code'], code)
        self.assertIsInstance(body['error'], str)
        return body

    def assertIdentityKept(self, listing):
        self.assertEqual(listing['id'], self.lid)
        self.assertEqual(listing['view_count'], 7)

    # ── append ──────────────────────────────────────────────────────────────
    def test_seller_appends_after_existing_photos_and_keeps_id_and_views(self):
        self.seed_images(1)
        self.as_user('seller')
        r = self.post_images('a.jpg', 'b.png')
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        self.assertTrue(body['ok'])
        imgs = body['listing']['images']
        self.assertEqual(len(imgs), 3)
        self.assertEqual([i['order'] for i in imgs], [0, 1, 2])
        self.assertEqual(imgs[1]['url'], 'https://cdn.test/listings/fake/1-a.jpg')
        self.assertEqual(self.r2.uploads, ['listings/fake/1-a.jpg', 'listings/fake/2-b.png'])
        self.assertEqual(self.r2.deletes, [])
        self.assertIdentityKept(body['listing'])
        self.assertIdentityKept(self.listing())

    def test_other_user_cannot_append_and_nothing_is_uploaded(self):
        self.as_user('other')
        self.assertCoded(self.post_images('a.jpg'), 404, 'LISTING_NOT_FOUND')
        self.assertEqual(self.r2.uploads, [])
        self.assertEqual(len(self.listing()['images']), 0)

    def test_unknown_listing_is_404(self):
        self.as_user('seller')
        r = self.client.post('/api/market/listings/nope/images',
                             data={'images': [(BytesIO(b'x'), 'a.jpg')]}, content_type='multipart/form-data')
        self.assertCoded(r, 404, 'LISTING_NOT_FOUND')

    def test_limit_counts_existing_photos_and_refuses_before_upload(self):
        self.seed_images(2)
        self.as_user('seller')
        body = self.assertCoded(self.post_images('a.jpg', 'b.jpg'), 400, 'TOO_MANY_IMAGES')
        self.assertEqual(body['params'], {'max': MAX_IMAGES})
        self.assertEqual(self.r2.uploads, [])
        self.assertEqual(len(self.listing()['images']), 2)
        # Exactly the remaining room is fine.
        r = self.post_images('a.jpg')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.get_json()['listing']['images']), 3)
        # And a full listing takes nothing more.
        self.assertCoded(self.post_images('c.jpg'), 400, 'TOO_MANY_IMAGES')

    def test_empty_request_type_and_size_are_rejected_before_upload(self):
        self.as_user('seller')
        r = self.client.post(f'/api/market/listings/{self.lid}/images', data={}, content_type='multipart/form-data')
        self.assertCoded(r, 400, 'NO_IMAGES')
        body = self.assertCoded(self.post_images('a.jpg', 'anim.gif'), 400, 'IMAGE_TYPE')
        self.assertEqual(body['params'], {'name': 'anim.gif'})
        body = self.assertCoded(self.post_images('big.jpg', size=r2_manager.MAX_IMAGE_SIZE + 1), 400, 'IMAGE_TOO_LARGE')
        self.assertEqual(body['params']['name'], 'big.jpg')
        self.assertEqual(self.r2.uploads, [])

    def test_upload_failure_midway_removes_what_was_uploaded(self):
        self.as_user('seller')
        self.r2.fail_upload_at = 2
        self.assertCoded(self.post_images('a.jpg', 'b.jpg'), 500, 'IMAGE_UPLOAD_FAILED')
        self.assertEqual(self.r2.uploads, ['listings/fake/1-a.jpg'])
        self.assertEqual(self.r2.deletes, ['listings/fake/1-a.jpg'])
        self.assertEqual(len(self.listing()['images']), 0)
        self.assertIdentityKept(self.listing())

    def test_db_failure_after_upload_removes_the_objects(self):
        self.as_user('seller')
        with patch.object(db, 'append_listing_images', side_effect=RuntimeError('disk full')):
            self.assertCoded(self.post_images('a.jpg', 'b.jpg'), 500, 'IMAGE_UPLOAD_FAILED')
        self.assertEqual(sorted(self.r2.deletes), sorted(self.r2.uploads))
        self.assertEqual(len(self.listing()['images']), 0)

    def test_concurrent_overshoot_is_caught_in_the_transaction(self):
        # Pre-flight saw room for two; another request filled the listing
        # before the rows were written. The DB step refuses and R2 is cleaned.
        self.as_user('seller')
        real = db.append_listing_images
        def crowded(listing_id, seller, uploads, max_images, allow_any=False):
            self.seed_images(2)
            return real(listing_id, seller, uploads, max_images, allow_any=allow_any)
        with patch.object(db, 'append_listing_images', side_effect=crowded):
            self.assertCoded(self.post_images('a.jpg', 'b.jpg'), 400, 'TOO_MANY_IMAGES')
        self.assertEqual(sorted(self.r2.deletes), sorted(self.r2.uploads))
        self.assertEqual(len(self.listing()['images']), 2)

    # ── remove ──────────────────────────────────────────────────────────────
    def test_seller_removes_one_photo_and_its_object(self):
        ids = self.seed_images(3)
        self.as_user('seller')
        r = self.client.delete(f'/api/market/listings/{self.lid}/images/{ids[1]}')
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        self.assertEqual([i['id'] for i in body['listing']['images']], [ids[0], ids[2]])
        self.assertEqual(self.r2.deletes, ['listings/old/1.jpg'])
        self.assertIdentityKept(body['listing'])
        self.assertIdentityKept(self.listing())

    def test_remove_is_fine_when_r2_delete_fails(self):
        ids = self.seed_images(1)
        self.as_user('seller')
        self.r2.delete_ok = False
        r = self.client.delete(f'/api/market/listings/{self.lid}/images/{ids[0]}')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.listing()['images'], [])

    def test_other_user_cannot_remove(self):
        ids = self.seed_images(1)
        self.as_user('other')
        r = self.client.delete(f'/api/market/listings/{self.lid}/images/{ids[0]}')
        self.assertCoded(r, 404, 'LISTING_NOT_FOUND')
        self.assertEqual(self.r2.deletes, [])
        self.assertEqual(len(self.listing()['images']), 1)

    def test_missing_photo_and_photo_on_another_listing_are_404(self):
        self.seed_images(1)
        other_lid = db.create_listing('seller', 'Chair', 'oak', 20.0, 'furniture', 'dm')
        foreign = db.add_image(other_lid, 'https://cdn.test/o.jpg', 'listings/o.jpg', 0)
        self.as_user('seller')
        self.assertCoded(self.client.delete(f'/api/market/listings/{self.lid}/images/nope'), 404, 'IMAGE_NOT_FOUND')
        self.assertCoded(self.client.delete(f'/api/market/listings/{self.lid}/images/{foreign}'), 404, 'IMAGE_NOT_FOUND')
        self.assertEqual(self.r2.deletes, [])
        self.assertEqual(len(db.get_listing(other_lid)['images']), 1)

    def test_login_required(self):
        r = self.client.delete(f'/api/market/listings/{self.lid}/images/x')
        self.assertEqual(r.status_code, 401)
        r = self.post_images('a.jpg')
        self.assertEqual(r.status_code, 401)


if __name__ == '__main__':
    unittest.main()
