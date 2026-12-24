"""Run: python -m pytest tests/test_export_photos.py -v

How the Market exports get their photos (export_card.fetch_bytes /
decode_photo / fetch_thumbnail, export_pdf.fetch_photo / render_pdf).

On 2026-12-24 a cold export of 15 live listings came back with 7 main photos
missing. Each of the seven downloaded and decoded cleanly on its own; in the
export they were the last seven in the download queue (first photos were
queued behind every second and third photo) and were dropped at the 10 s
limit, with nothing in the log. These tests pin the repair:

- a JPEG whose tail is missing is still drawn, for that one photo only
  (ImageFile.LOAD_TRUNCATED_IMAGES stays off);
- a download that times out once and then works is used; 429 and 5xx get the
  same single retry, a 404 does not; a retry never starts past the deadline;
- a photo that keeps failing is logged with listing id, address, error and
  time spent;
- first photos are fetched first; a listing whose first photo is missing
  shows its next one; `missing` counts what is not in the file;
- the share card falls back and logs the same way.

No test touches the network.
"""
import io
import logging
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

import requests
from PIL import Image, ImageFile

from Backend.Service import export_card, export_pdf


def _jpeg(w=1600, h=1200):
    out = io.BytesIO()
    Image.effect_noise((w, h), 60).convert('RGB').save(out, 'JPEG', quality=85)
    return out.getvalue()


RAW = _jpeg()
TRUNCATED = RAW[:-len(RAW) // 3]          # the last third never arrived


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f'{status} error', response=resp)


def _listing(i, photos=1):
    return dict(id=f'l{i}', title=f'Lamp {i}', description='Warm light', price=12.0, category='furniture',
                condition='used_6m', status='active', pickup_available=True, delivery_available=False,
                images=[{'id': n, 'url': f'https://r2.test/{i}-{n}.jpg', 'order': n} for n in range(photos)],
                updated_at='2026-12-24T00:00:00')


class DecodeCase(unittest.TestCase):
    def test_truncated_jpeg_is_refused_by_pillow_but_drawn_by_the_export(self):
        with self.assertRaises(OSError):
            with Image.open(io.BytesIO(TRUNCATED)) as im:
                im.load()
        data, w, h = export_pdf.compress_photo(TRUNCATED, 1200)
        self.assertEqual((w, h), (1200, 900))
        self.assertEqual(Image.open(io.BytesIO(data)).format, 'JPEG')
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)        # relaxed for this photo, not the process

    def test_truncated_jpeg_makes_a_share_card_thumbnail(self):
        export_card._thumb_cache.clear()
        with patch.object(export_card, '_fetch_bytes', return_value=TRUNCATED):
            img = export_card.fetch_thumbnail('https://r2.test/cut.jpg')
        self.assertEqual(img.size, (export_card.THUMB, export_card.THUMB))
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)
        export_card._thumb_cache.clear()

    def test_other_broken_files_still_fail(self):
        with self.assertRaises(Exception):
            export_pdf.compress_photo(b'not an image', 600)
        with self.assertRaises(Exception):
            export_pdf.compress_photo(RAW[:200], 600)            # no image data at all

    def test_reduced_decode_still_reaches_the_asked_edge(self):
        _, w, h = export_pdf.compress_photo(_jpeg(4032, 3024), 1200)
        self.assertEqual((w, h), (1200, 900))


class RetryCase(unittest.TestCase):
    def fetch(self, effects, **kw):
        calls = []

        def attempt(url, timeout=export_card.FETCH_TIMEOUT):
            calls.append(timeout)
            effect = effects[min(len(calls), len(effects)) - 1]
            if isinstance(effect, Exception):
                raise effect
            return effect
        with patch.object(export_card, '_fetch_bytes', side_effect=attempt):
            try:
                return export_card.fetch_bytes('https://r2.test/a.jpg', sleep=lambda s: None, **kw), calls
            except Exception as exc:
                return exc, calls

    def test_timeout_then_success(self):
        got, calls = self.fetch([requests.Timeout('read timed out'), RAW])
        self.assertEqual(got, RAW)
        self.assertEqual(len(calls), 2)

    def test_429_and_5xx_are_retried_once(self):
        for status in (429, 500, 503):
            got, calls = self.fetch([_http_error(status), RAW])
            self.assertEqual(got, RAW, status)
            self.assertEqual(len(calls), 2, status)

    def test_404_is_not_retried(self):
        got, calls = self.fetch([_http_error(404), RAW])
        self.assertIsInstance(got, requests.HTTPError)
        self.assertEqual(len(calls), 1)

    def test_always_failing_stops_after_two_attempts(self):
        got, calls = self.fetch([requests.Timeout('read timed out')])
        self.assertIsInstance(got, requests.Timeout)
        self.assertEqual(len(calls), 2)

    def test_retry_stays_inside_the_export_deadline(self):
        now = [100.0]

        def clock():
            return now[0]

        def attempt(url, timeout=export_card.FETCH_TIMEOUT):
            attempt.timeouts.append(timeout)
            now[0] += timeout                       # the attempt used all the time it was given
            raise requests.Timeout('read timed out')
        attempt.timeouts = []
        with patch.object(export_card, '_fetch_bytes', side_effect=attempt):
            with self.assertRaises((requests.Timeout, TimeoutError)):
                export_card.fetch_bytes('https://r2.test/a.jpg', deadline_at=107.0, clock=clock, sleep=lambda s: None)
        self.assertEqual(attempt.timeouts, [export_card.FETCH_TIMEOUT, 2.0])    # 5 s, then only the 2 s left
        self.assertLessEqual(now[0], 107.0)
        # Past the deadline nothing is attempted at all.
        with patch.object(export_card, '_fetch_bytes') as never:
            with self.assertRaises(TimeoutError):
                export_card.fetch_bytes('https://r2.test/a.jpg', deadline_at=99.0, clock=clock)
        never.assert_not_called()


class PdfPhotoCase(unittest.TestCase):
    def setUp(self):
        export_pdf._photo_cache.clear()
        self.addCleanup(export_pdf._photo_cache.clear)

    def test_fetch_photo_recovers_from_one_timeout(self):
        effects = iter([requests.Timeout('read timed out'), RAW])

        def attempt(url, timeout=5):
            effect = next(effects)
            if isinstance(effect, Exception):
                raise effect
            return effect
        with patch.object(export_card, '_fetch_bytes', side_effect=attempt), \
             patch.object(export_card, 'FETCH_RETRY_PAUSE', 0):
            photo = export_pdf.fetch_photo('https://r2.test/a.jpg', 600)
        self.assertEqual((photo[1], photo[2]), (600, 450))

    def test_a_photo_that_keeps_failing_is_logged_with_its_listing(self):
        def attempt(url, timeout=5):
            if url.endswith('1-0.jpg'):
                raise requests.Timeout('read timed out')
            return RAW
        with patch.object(export_card, '_fetch_bytes', side_effect=attempt), \
             patch.object(export_card, 'FETCH_RETRY_PAUSE', 0), \
             self.assertLogs(export_card.log, logging.WARNING) as logs:
            r = export_pdf.render_pdf([_listing(1, photos=2), _listing(2)], 'seller', 'en', {}, date='2026-12-24')
        self.assertEqual(r['missing'], 1)
        self.assertTrue(r['complete'])                    # failed, not late: the file is final
        self.assertEqual(len(logs.output), 1)
        line = logs.output[0]
        for part in ('listing=l1', 'url=https://r2.test/1-0.jpg', 'Timeout', 'read timed out', 'elapsed='):
            self.assertIn(part, line)

    def test_first_photos_are_queued_first(self):
        asked = []

        def fetch(url, edge, quality):
            asked.append(url)
            return export_pdf.compress_photo(RAW, edge, quality)
        with patch.object(export_pdf.export_collection._pool, 'submit', side_effect=lambda fn, u: _Done(fn(u))):
            export_pdf.render_pdf([_listing(1, photos=3), _listing(2, photos=3), _listing(3)], 'seller', 'en', {},
                                  fetch=fetch, date='2026-12-24')
        self.assertEqual(set(asked[:3]),
                         {'https://r2.test/1-0.jpg', 'https://r2.test/2-0.jpg', 'https://r2.test/3-0.jpg'})
        self.assertEqual(len(asked), 7)

    def test_next_photo_stands_in_for_a_missing_first_one(self):
        def fetch(url, edge, quality):
            return None if url.endswith('1-0.jpg') or '2-' in url else export_pdf.compress_photo(RAW, edge, quality)
        seen = {}
        real = export_pdf.build_pdf

        def spy(plan, photos, *a, **kw):
            for it in export_pdf.plan_items(plan):
                seen[it['id']] = [u for u in it['photos'] if photos.get(u) is not None]
            return real(plan, photos, *a, **kw)
        with patch.object(export_pdf, 'build_pdf', side_effect=spy), self.assertLogs(export_card.log, logging.WARNING):
            r = export_pdf.render_pdf([_listing(1, photos=3), _listing(2, photos=2), _listing(3, photos=0)],
                                      'seller', 'en', {}, fetch=fetch, date='2026-12-24')
        self.assertEqual(seen['l1'], ['https://r2.test/1-1.jpg', 'https://r2.test/1-2.jpg'])
        self.assertEqual(r['missing'], 3)                 # 1-0, 2-0, 2-1; the listing with no photos is not "missing"

    def test_exporting_again_after_a_failed_photo_really_tries_again(self):
        """The dialog says "export again in a moment": a file with a photo
        left out must not come back out of the 60-second cache."""
        export_pdf._cache.clear()
        self.addCleanup(export_pdf._cache.clear)
        down = [True]

        def attempt(url, timeout=5):
            if down[0]:
                raise requests.Timeout('read timed out')
            return RAW
        with patch.object(export_card, '_fetch_bytes', side_effect=attempt), \
             patch.object(export_card, 'FETCH_RETRY_PAUSE', 0), self.assertLogs(export_card.log, logging.WARNING):
            first = export_pdf.export_pdf([_listing(1)], 'seller', 'en', {}, date='2026-12-24')
            down[0] = False
            second = export_pdf.export_pdf([_listing(1)], 'seller', 'en', {}, date='2026-12-24')
            third = export_pdf.export_pdf([_listing(1)], 'seller', 'en', {}, date='2026-12-24')
        self.assertEqual((first['missing'], second['missing']), (1, 0))
        self.assertGreater(len(second['pdf']), len(first['pdf']))     # the photo is in it now
        self.assertIs(second, third)                                  # a whole file is cached


def _Done(value):
    """A finished future, so the pool runs in the caller's order."""
    f = Future()
    f.set_result(value)
    return f


class CardPhotoCase(unittest.TestCase):
    def test_card_uses_the_next_photo_and_logs_the_missing_one(self):
        asked = []

        def fetch(url):
            asked.append(url)
            return None if url.endswith('-0.jpg') else Image.new('RGB', (export_card.THUMB,) * 2, (200, 30, 30))
        with self.assertLogs(export_card.log, logging.WARNING) as logs:
            png = export_card.render_card([_listing(1, photos=2)], 'seller', 'en', {}, fetch=fetch)
        self.assertEqual(asked, ['https://r2.test/1-0.jpg', 'https://r2.test/1-1.jpg'])
        img = Image.open(io.BytesIO(png)).convert('RGB')
        header = export_card.PAD_Y + int(export_card.F_WORDMARK * 1.2) + 4 * export_card.SCALE \
            + int(export_card.F_URL * 1.3) + 12 * export_card.SCALE + 2 + 16 * export_card.SCALE
        self.assertEqual(img.getpixel((export_card.PAD_X + 40, header + export_card.ROW_PAD + 40)), (200, 30, 30))
        self.assertIn('listing=l1', logs.output[0])
        self.assertIn('url=https://r2.test/1-0.jpg', logs.output[0])

    def test_fetch_thumbnail_notes_why_it_failed(self):
        export_card._thumb_cache.clear()
        with patch.object(export_card, '_fetch_bytes', side_effect=_http_error(404)):
            self.assertIsNone(export_card.fetch_thumbnail('https://r2.test/gone.jpg'))
        with self.assertLogs(export_card.log, logging.WARNING) as logs:
            export_card.log_missing_photo('share card', 'l9', 'https://r2.test/gone.jpg')
        self.assertIn('404', logs.output[0])
        self.assertIn('listing=l9', logs.output[0])

    def test_a_card_whose_photos_all_time_out_stops_at_its_deadline(self):
        """Retries and stand-in photos share one limit for the whole card."""
        export_card._thumb_cache.clear()
        attempts = []

        def hang(url, timeout=5):
            attempts.append(timeout)
            time.sleep(min(timeout, 0.2))
            raise requests.Timeout('read timed out')
        rows = [_listing(i, photos=3) for i in range(8)]
        started = time.monotonic()
        with patch.object(export_card, '_fetch_bytes', side_effect=hang), \
             patch.object(export_card, 'CARD_DEADLINE', 0.5), patch.object(export_card, 'FETCH_RETRY_PAUSE', 0), \
             self.assertLogs(export_card.log, logging.WARNING):
            png = export_card.render_card(rows, 'seller', 'en', {})
        self.assertLess(time.monotonic() - started, 3.0)              # 24 photos x 2 tries x 0.2 s would be ~10 s
        self.assertTrue(all(t <= 0.5 for t in attempts), max(attempts))
        self.assertTrue(png.startswith(b'\x89PNG'))


if __name__ == '__main__':
    unittest.main()
