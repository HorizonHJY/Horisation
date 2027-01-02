"""Reserve, sell and review from the chat: which cards the server posts, to whom, how often.

Run: python -m pytest tests/test_chat_deal_flow.py -q
"""
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

from Backend.Controller import market_db as db, moderation_db
from tests.test_market_error_codes import _RouteCase
from tests.test_meetup_lifecycle import Recorder


class ChatDealFlowTest(_RouteCase):
    ROUTES = ['_send_meetup_card', '_send_market_card', '_push_other_party', '_listing_card', '_notify_deal', '_notify_review',
              '_offer_payload', '_notify_offer_update', 'share_listing_route', 'reserve_listing_route', 'mark_sold', 'restore_listing',
              'post_deal_review', 'list_pending_deals', 'propose_offer', 'respond_offer', '_redact_reserved_for']

    def setUp(self):
        super().setUp()
        self.rec = Recorder()
        modules = patch.dict(sys.modules, {
            'Backend.Controller.socketio_instance': SimpleNamespace(socketio=self.rec.socketio),
            'Backend.Controller.friends_socket': SimpleNamespace(_schedule_push=self.rec._schedule_push),
            'Backend.Controller.online_registry': SimpleNamespace(is_online=self.rec.is_online),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.xp = []
        self.scope['xp_db'] = SimpleNamespace(award=lambda *a: self.xp.append(a), award_review_xp=lambda *a: None)
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm', negotiable=True)
        self.as_user('seller')

    def post(self, path, body=None, method='post', as_user=None):
        self.as_user(as_user or 'seller')
        return getattr(self.client, method)(f'/api/market/{path}', json=body or {})

    def sell(self, buyer='buyer'):
        return self.post(f'listings/{self.lid}/sold', {'buyer': buyer})

    def cards(self, kind, other='buyer'):
        prefix = f'[sys:{kind}]'
        return [json.loads(m['content'][len(prefix):]) for event, room, m in self.rec.emits
                if event == 'chat_message' and room == f'user_{other}' and m['content'].startswith(prefix)]

    def pending(self, user):
        return [d['listing_id'] for d in self.post('deals/pending', method='get', as_user=user).get_json()['deals']]

    def test_sold_posts_one_card_and_opens_a_review_for_both(self):
        deal = self.sell().get_json()['deal']
        card, = self.cards('sold')
        self.assertEqual(self.cards('sold', 'seller'), [card])
        self.assertEqual({k: card[k] for k in ('deal_id', 'listing_id', 'title', 'price', 'buyer', 'seller')},
                         {'deal_id': deal['id'], 'listing_id': self.lid, 'title': 'Desk lamp', 'price': 12.0,
                          'buyer': 'buyer', 'seller': 'seller'})
        self.assertEqual([self.pending(u) for u in ('seller', 'buyer', 'other')], [[self.lid], [self.lid], []])
        self.assertEqual([u for u, _ in self.rec.pushes], ['buyer'])

    def test_a_deal_to_review_carries_the_first_photo(self):
        self.sell()
        thumb = lambda: self.post('deals/pending', method='get').get_json()['deals'][0]['thumb']
        self.assertIsNone(thumb())
        with db.Session() as s:
            s.add_all([db.ListingImage(listing_id=self.lid, r2_key=k, r2_url=f'https://img.test/{k}', display_order=i)
                       for i, k in ((1, 'back'), (0, 'front'))])
            s.commit()
        self.assertEqual(thumb(), 'https://img.test/front')

    def test_a_repeated_tap_changes_nothing(self):
        self.sell()
        emits = len(self.rec.emits)
        self.assertCoded(self.sell(), 400, 'SOLD_NOT_ALLOWED')
        self.assertCoded(self.sell('other'), 400, 'SOLD_NOT_ALLOWED')
        self.assertEqual((len(self.rec.emits), len(self.xp)), (emits, 2))
        self.assertEqual(self.pending('other'), [])

    def test_only_the_seller_can_sell_or_undo(self):
        self.assertCoded(self.post(f'listings/{self.lid}/sold', {'buyer': 'buyer'}, as_user='buyer'), 404, 'LISTING_NOT_FOUND')
        self.sell()
        emits = len(self.rec.emits)
        self.assertCoded(self.post(f'listings/{self.lid}/restore', as_user='buyer'), 404, 'RESTORE_NOT_ALLOWED')
        self.assertEqual((len(self.rec.emits), self.pending('buyer')), (emits, [self.lid]))

    def test_the_card_names_the_agreed_price_only_to_who_agreed_on_it(self):
        offer = self.post(f'listings/{self.lid}/offers', {'amount': 9}, as_user='buyer').get_json()['offer']
        self.assertEqual(self.post(f"offers/{offer['id']}/respond", {'action': 'accept'}).status_code, 200)
        self.sell('other')
        self.assertEqual([c['price'] for c in self.cards('sold', 'other')], [12.0])
        self.assertEqual(self.cards('sold', 'buyer'), [])

        self.post(f'listings/{self.lid}/restore')
        offer = self.post(f'listings/{self.lid}/offers', {'amount': 8}, as_user='buyer').get_json()['offer']
        self.post(f"offers/{offer['id']}/respond", {'action': 'accept'})
        self.sell()
        self.assertEqual([c['price'] for c in self.cards('sold')], [8.0])

    def test_undo_calls_the_deal_off_and_tells_the_buyer_once(self):
        deal = self.sell().get_json()['deal']
        self.assertEqual(self.post(f'listings/{self.lid}/restore').get_json()['listing']['status'], 'active')
        self.assertEqual(self.cards('sold_update'), [{'deal_id': deal['id'], 'listing_id': self.lid,
                                                      'title': 'Desk lamp', 'status': 'cancelled'}])
        self.assertEqual(self.pending('seller') + self.pending('buyer'), [])
        self.assertCoded(self.post(f"deals/{deal['id']}/review", {'rating': 5}, as_user='buyer'), 404, 'DEAL_NOT_FOUND')
        self.assertCoded(self.post(f'listings/{self.lid}/restore'), 404, 'RESTORE_NOT_ALLOWED')
        self.assertEqual(len(self.cards('sold_update')), 1)
        # Sold again, to somebody else this time: a new deal, and the first buyer is out of it.
        self.assertNotEqual(self.sell('other').get_json()['deal']['id'], deal['id'])
        self.assertEqual((self.pending('buyer'), self.pending('other')), ([], [self.lid]))

    def test_a_second_review_is_refused_and_a_finished_deal_is_not_called_off(self):
        deal = self.sell().get_json()['deal']
        review = f"deals/{deal['id']}/review"
        self.assertEqual(self.post(review, {'rating': 5}).status_code, 201)
        self.assertCoded(self.post(review, {'rating': 1}), 409, 'ALREADY_REVIEWED')
        self.assertEqual((self.pending('seller'), self.pending('buyer')), ([], [self.lid]))
        self.assertEqual(self.post(review, {'rating': 4}, as_user='buyer').status_code, 201)
        self.post(f'listings/{self.lid}/restore')
        self.assertEqual(self.cards('sold_update'), [])

    def test_a_review_posts_one_card_from_its_author_without_what_it_says(self):
        for first, second in (('seller', 'buyer'), ('buyer', 'seller')):
            with self.subTest(first=first):
                deal = self.sell().get_json()['deal']
                review = f"deals/{deal['id']}/review"
                for me, other, both in ((first, second, False), (second, first, True)):
                    self.rec.emits.clear()
                    self.rec.pushes.clear()
                    said = {'rating': 2, 'tags': ['onTime'], 'note': 'never in the chat'}
                    self.assertEqual(self.post(review, said, as_user=me).status_code, 201)
                    self.assertEqual(self.post(review, said, as_user=me).status_code, 409)
                    card, = self.cards('reviewed', other)
                    self.assertEqual(self.cards('reviewed', me), [card])
                    self.assertEqual(card, {'deal_id': deal['id'], 'listing_id': self.lid, 'title': 'Desk lamp', 'thumb': None,
                                            'buyer': 'buyer', 'seller': 'seller', 'both': both})
                    self.assertEqual({m['sender'] for e, _, m in self.rec.emits if e == 'chat_message'}, {me})
                    self.assertEqual([u for u, _ in self.rec.pushes], [other])
                    sent = json.dumps([self.rec.emits, self.rec.pushes], default=str)
                    for word in ('rating', 'tags', 'note', 'onTime', 'never in the chat'):
                        self.assertNotIn(word, sent)
                self.post(f'listings/{self.lid}/restore')

    def test_a_review_between_blocked_people_or_with_a_broken_chat_is_still_saved(self):
        deal = self.sell().get_json()['deal']
        review = f"deals/{deal['id']}/review"
        moderation_db.block('seller', 'buyer')
        self.rec.pushes.clear()
        self.assertEqual(self.post(review, {'rating': 5}, as_user='buyer').status_code, 201)
        self.assertEqual((self.cards('reviewed', 'seller'), self.rec.pushes), ([], []))
        moderation_db.unblock('seller', 'buyer')
        with patch.dict(self.scope, {'_send_market_card': lambda *a: 1 / 0}):
            self.assertEqual(self.post(review, {'rating': 5}).status_code, 201)
        self.assertEqual(self.pending('seller') + self.pending('buyer'), [])

    def test_sold_without_a_buyer_posts_nothing(self):
        self.assertIsNone(self.sell(None).get_json()['deal'])
        self.assertEqual((self.rec.emits, self.rec.pushes), ([], []))

    def test_nothing_reaches_the_chat_of_blocked_people(self):
        moderation_db.block('buyer', 'seller')
        self.assertEqual(self.sell().status_code, 200)
        self.assertEqual([e for e, _, _ in self.rec.emits], ['deal_review_pending'] * 2)
        self.assertEqual(self.rec.pushes, [])

    def test_reserving_twice_posts_one_card(self):
        self.rec.online.add('buyer')
        for _ in range(2):
            self.assertEqual(self.post(f'listings/{self.lid}/reserve', {'buyer': 'buyer'}, 'put').status_code, 200)
        card, = self.cards('reserved')
        self.assertEqual(sorted(card), ['buyer', 'listing_id', 'price', 'seller', 'thumb', 'title'])
        self.assertEqual(self.rec.pushes, [])

    def share(self, to='buyer', as_user='seller'):
        return self.post(f'listings/{self.lid}/share', {'to': to}, as_user=as_user)

    def test_sharing_my_listing_puts_one_card_in_the_chat(self):
        res = self.share()
        self.assertEqual(res.status_code, 201)
        card, = self.cards('listing')
        self.assertEqual(self.cards('listing', 'seller'), [card])
        self.assertEqual(card, {'listing_id': self.lid, 'title': 'Desk lamp', 'price': 12.0, 'thumb': None,
                                'buyer': 'buyer', 'seller': 'seller'})
        self.assertEqual((res.get_json()['message']['sender'], [u for u, _ in self.rec.pushes]), ('seller', ['buyer']))
        self.assertEqual(db.get_listing(self.lid)['status'], 'active')
        self.assertEqual(db.get_candidate_buyers('seller', self.lid), [])      # shown it, did not ask about it
        self.rec.online.add('buyer')
        self.share()
        self.assertEqual(len(self.rec.pushes), 1)

    def test_only_the_owner_shares_and_only_what_is_for_sale(self):
        self.assertCoded(self.share('other', as_user='buyer'), 403, 'SELLER_ONLY')
        for to in ('nobody', 'seller', None, ['buyer']):
            self.assertCoded(self.share(to), 400, 'USER_NOT_FOUND')
        self.assertCoded(self.post('listings/missing/share', {'to': 'buyer'}), 404, 'LISTING_NOT_FOUND')
        for status in ('reserved', 'paused', 'sold'):
            db.set_listing_status(self.lid, status)
            self.assertCoded(self.share(), 400, 'LISTING_UNAVAILABLE')
        self.assertEqual((self.rec.emits, self.rec.pushes), ([], []))

    def test_a_listing_is_not_shared_with_blocked_people_or_when_hidden(self):
        moderation_db.block('buyer', 'seller')
        self.assertCoded(self.share(), 403, 'BLOCKED')
        with moderation_db.Session() as s:
            s.add(moderation_db.HiddenContent(target_type='listing', target_id=self.lid, hidden_by='horizon'))
            s.commit()
        self.assertCoded(self.share('other'), 404, 'LISTING_NOT_FOUND')
        self.assertEqual((self.rec.emits, self.rec.pushes), ([], []))
