import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('QTWEBENGINE_DISABLE_SANDBOX', '1')

from worker_model import answer
from workspace_agents import Worker, worker_spec


def speech(text, status='final', key='one'):
    return dict(type='speech', id=key, text=text, status=status)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.fast = self.worker('Ideas', prompt='Expand ideas', feeds=['mic', 'system'], model='test')
        self.slow = self.worker('Critic', prompt='Check facts', drafts=False)

    def worker(self, name, **settings):
        w = Worker(dict(name=name, **settings), clock=lambda: self.now)
        w.send = Mock()
        w.start()
        w.briefing('Shared context')
        return w

    def test_independent_contexts_coalesce_revisions_and_keep_finals_during_generation(self):
        a, b = self.fast, self.slow
        for w in (a, b):
            w.receive('mic', speech('Draft', 'draft'))
            w.tick()
        b.send.assert_not_called()
        self.assertEqual(a.send.call_args.args[0]['model'], 'test')
        for w in (a, b):
            w.receive('mic', speech('Revised', 'draft'))
            w.receive('mic', speech('Final'))
            w.receive('system', speech('Guest'))
        a.complete('Obsolete')
        a.tick()
        self.assertEqual(a.send.call_count, 1)
        self.now = 2
        for w, role in [(a, 'Expand ideas'), (b, 'Check facts')]:
            w.tick()
            expected = [role, 'Shared context', 'mic: Final']
            if w is a:
                expected.append('system: Guest')
            self.assertEqual([m['content'] for m in w.send.call_args.args[0]['messages']], expected)
        a.receive('mic', speech('Next', key='two'))
        a.complete('First answer')
        self.now = 63
        a.tick()
        b.tick()
        self.assertTrue(b.error)
        self.assertEqual(a.send.call_count, 3)
        self.assertEqual([i['text'] for i in a.history.latest()[0]], ['Shared context', 'First answer'])
        self.assertNotIn('First answer', str(b.messages()))

    def test_adapter_never_executes_tools_and_does_not_accept_privileged_settings(self):
        with patch('worker_model.api.chat', return_value=dict(content='OK', tool_calls=[{'name': 'click'}])) as chat:
            with self.assertRaises(ValueError):
                answer('local', 'model', [], 'session')
            self.assertIsNone(chat.call_args.args[1])
        for extra in [dict(server='elsewhere'), dict(mouse_write=True), dict(capture={'monitor': 0})]:
            with self.assertRaises(ValueError):
                worker_spec(dict(name='A', prompt='B', **extra))
