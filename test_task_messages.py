import unittest

from task_messages import MessageBus, Route, validate_outbox


class Messaging(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.bus = MessageBus(lambda: self.now)
        self.link = Route('agent', 'paper', alias='note')
        self.bus.connect(self.link)

    def send(self, text, **options):
        return self.bus.send('agent', dict(id='note', message=dict(type='text', text=text), **options))

    def test_fifo_latest_and_commit_only_on_submission(self):
        self.send('one')
        self.send('two', latest='text')
        callbacks = []
        preview = self.bus.read('paper', on_delivery=callbacks)
        self.assertEqual(preview, self.bus.read('paper', on_delivery=[]))
        self.send('three')
        self.send('four', latest='text')
        callbacks[0]()
        self.assertEqual([m['data']['text'] for m in self.bus.read('paper')], ['three', 'four'])
        self.assertEqual(self.bus.boxes['paper'].counts['replaced'], 1)

    def test_dispatch_keeps_unchanged_targets_and_rejects_replaced_sources(self):
        first = Route('paper', 'clock', channel='news')
        self.bus.connect(first)
        self.send('update')
        dispatch = self.bus.dispatch('paper', self.bus.read('paper'))
        self.bus.connect(Route('paper', 'late', channel='news'))
        item = dict(channel='news', message={})
        self.assertEqual(self.bus.send('paper', item, dispatch=dispatch)['rejected'], 1)
        self.assertEqual(len(self.bus.read('clock')), 1)
        self.assertFalse(self.bus.read('late'))
        self.bus.disconnect(self.link)
        with self.assertRaisesRegex(ValueError, 'withdrawn'):
            self.bus.send('paper', item, dispatch=dispatch)

    def test_focus_changes_only_the_main_leg_of_an_inflight_broadcast(self):
        bus = self.bus
        bus.connect(Route('paper', 'agent', channel='news', delivery='immediate'))
        bus.connect(Route('paper', 'layout', channel='news'))
        with bus.privacy.transition(True):
            dispatch = bus.dispatch('paper', [])
        with bus.privacy.transition(False):
            pass
        result = bus.send('paper', dict(channel='news', message={'text': 'private'}), dispatch=dispatch)
        self.assertEqual((result['queued'], result['rejected']), (1, 1))
        self.assertFalse(bus.read('agent'))
        self.assertEqual(bus.read('layout')[0]['data'], {'text': 'private'})

    def test_main_requests_receipts_waiters_and_retries_share_one_scope(self):
        bus = self.bus
        bus.connect(Route('paper', 'agent', delivery='inbox'))
        mid = self.send('delivered', wait_for_reply=True, key='key')['message_id']
        finished = []
        bus.wait(mid, 'paper', lambda *args: finished.append(args))
        bus.read('paper')
        self.send('queued')
        with bus.privacy.transition(True):
            self.assertFalse(bus.read('paper'))
            with self.assertRaises(ValueError):
                self.send('closed')
        with bus.privacy.transition(False):
            pass
        with self.assertRaisesRegex(ValueError, 'expired'):
            bus.send('paper', dict(id='agent', reply_to=mid, message={}))
        self.assertEqual(finished, [('blocked', None, True)])
        self.assertNotEqual(self.send('fresh', key='key')['message_id'], mid)

    def test_no_eviction_and_bounded_reads(self):
        for i in range(64):
            self.send(i)
        with self.assertRaisesRegex(ValueError, 'full'):
            self.send(64)
        self.assertEqual([m['data']['text'] for m in self.bus.read('paper')], list(range(16)))
        self.now = 60
        self.assertFalse(self.bus.read('paper'))
        self.assertEqual(self.bus.boxes['paper'].counts['expired'], 48)
        for _ in range(15):
            self.send('a' * 4000)
        with self.assertRaisesRegex(ValueError, 'full'):
            self.send('b' * 4000)

    def test_untrusted_fields_size_and_retry(self):
        for item in [dict(sender='agent'), dict(key='fake'), dict(channel='both'), dict(wait_for_reply=True),
                     dict(message={'data': float('nan')}), dict(message={'text': 'é' * 2048})]:
            with self.assertRaises(ValueError):
                validate_outbox([dict(id='paper', message={}) | item])
        first = self.send('hi', key='once')
        self.assertEqual(self.send('hi', key='once')['message_id'], first['message_id'])
        with self.assertRaises(ValueError):
            self.send('different', key='once')
        self.assertEqual(len(self.bus.read('paper')), 1)

    def test_busy_sender_keeps_retry_protection_until_expiry(self):
        first = self.send('one', key='first')
        for i in range(200):
            self.send(i, key=str(i), latest='counter')
        self.assertEqual(self.send('one', key='first'), dict(first, duplicate=True))

    def test_retry_ignores_json_order_but_never_retargets_a_new_approval(self):
        first = self.send('hi', key='once')
        retry = dict(message=dict(text='hi', type='text'), key='once', id='note')
        self.assertEqual(self.bus.send('agent', retry), dict(first, duplicate=True))
        self.bus.disconnect(self.link)
        with self.assertRaisesRegex(ValueError, 'No approved'):
            self.bus.send('agent', retry)
        self.bus.connect(Route('agent', 'other', alias='note'))
        with self.assertRaisesRegex(ValueError, 'fresh key'):
            self.bus.send('agent', retry)
        self.assertFalse(self.bus.read('other'))
        self.now = 60
        self.bus.send('agent', retry)
        self.assertEqual(len(self.bus.read('other')), 1)

    def test_only_approved_subscribers_receive_independent_snapshots(self):
        for who in ('paper', 'clock'):
            self.bus.connect(Route('timer', who, channel='alerts'))
        with self.assertRaises(ValueError):
            self.bus.send('timer', dict(id='paper', message={}))
        result = self.bus.send('timer', dict(channel='alerts', message={'list': [1]}))
        self.assertEqual(result['queued'], 2)
        self.bus.read('paper')[0]['data']['list'].clear()
        self.assertEqual(self.bus.read('clock')[0]['data'], {'list': [1]})
        self.assertFalse(self.bus.read('agent'))

    def test_replies_need_reverse_route_and_a_received_message(self):
        mid = self.send('hello')['message_id']
        reply = dict(id='agent', message={}, reply_to=mid)
        with self.assertRaises(ValueError):
            self.bus.send('paper', reply)
        self.bus.read('paper')
        with self.assertRaises(ValueError):
            self.bus.send('paper', reply)
        self.bus.connect(Route('paper', 'agent', delivery='inbox'))
        self.bus.send('paper', reply)
        self.assertFalse(self.bus.read('agent', waking=True))
        self.assertEqual(self.bus.read('agent')[0]['reply_to'], mid)
        self.bus.disconnect(self.link)
        with self.assertRaises(ValueError):
            self.bus.send('paper', reply)

    def test_batched_wake_preserves_each_payload_and_does_not_consume_silent_mail(self):
        self.bus.connect(Route('timer', 'agent', delivery='batched'))
        self.bus.connect(Route('other', 'agent', delivery='inbox'))
        self.bus.send('other', dict(id='agent', message={}))
        for i in range(9):
            self.bus.send('timer', dict(id='agent', message={'number': i}))
        self.now = 4.99
        self.assertFalse(self.bus.read('agent', waking=True))
        self.now = 5
        wake = self.bus.read('agent', waking=True)
        self.assertEqual([m['data']['number'] for m in wake], list(range(9)))
        for _ in range(10):
            self.bus.send('timer', dict(id='agent', message={}))
        self.assertEqual(len(self.bus.read('agent', waking=True)), 10)
        self.assertEqual([m['sender'] for m in self.bus.read('agent')], ['other'])

    def test_latest_value_keeps_the_first_batched_wake_deadline(self):
        self.bus.connect(Route('meter', 'agent', delivery='batched'))
        for self.now in range(5):
            self.bus.send('meter', dict(id='agent', message={'value': self.now}, latest='reading'))
            self.assertFalse(self.bus.read('agent', waking=True))
        self.now = 5
        wake, = self.bus.read('agent', waking=True)
        self.assertEqual(wake['data'], {'value': 4})

    def test_flood_isolated_to_route_and_sender(self):
        self.bus.connect(Route('agent', 'other'))
        for i in range(360):
            self.send(i, latest='x')
        with self.assertRaisesRegex(ValueError, 'rate'):
            self.send('overflow')
        self.bus.send('agent', dict(id='other', message={}))
        self.now = 1
        self.send('fresh', latest='x')
        self.assertEqual(self.bus.read('paper')[0]['data']['text'], 'fresh')
