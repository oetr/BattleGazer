from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from threading import Thread
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('QTWEBENGINE_DISABLE_SANDBOX', '1')

from PySide6.QtWidgets import QApplication

from permissions import Permissions, Terms, ToolProfile
from worker_endpoints import ModelConnection
from worker_model import answer
from workspace_agents import Worker, worker_spec


def speech(text, status='final', key='one'):
    return dict(type='speech', id=key, text=text, status=status)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.store = Permissions(ToolProfile.DESKTOP)
        self.store.workers_enabled = lambda: True
        self.fast = self.worker('Ideas', prompt='Expand ideas', feeds=['mic', 'system'], model='test')
        self.slow = self.worker('Critic', prompt='Check facts', drafts=False)

    def worker(self, name, **settings):
        w = Worker(dict(name=name, **settings), clock=lambda: self.now)
        w.send = Mock()
        w.start(self.store.authority.start(w.owner, w.spec))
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

    def test_silent_turn_keeps_input_and_can_answer_the_next_question(self):
        w = self.fast
        w.receive('mic', speech('Let me think'))
        w.tick()
        with patch('worker_model.api.codex_chat', return_value=dict(content='  ')):
            w.complete(answer('codex', '', w.messages(), 'session'))
        self.assertEqual(w.status, 'Waiting for speech')
        self.assertIsNone(w.health()['output_ms_ago'])
        self.now = 2
        w.receive('mic', speech('What next?', key='two'))
        w.tick()
        self.assertEqual([m['content'] for m in w.send.call_args.args[0]['messages'][-2:]],
                         ['mic: Let me think', 'mic: What next?'])
        w.complete('Try the next step.')
        self.assertEqual([m['text'] for m in w.history.latest()[0]], ['Shared context', 'Try the next step.'])

    def test_adapter_never_executes_tools_and_does_not_accept_privileged_settings(self):
        with patch('worker_model.api.chat', return_value=dict(content='OK', tool_calls=[{'name': 'click'}])) as chat:
            with self.assertRaises(ValueError):
                answer('local', 'model', [], 'session')
            self.assertIsNone(chat.call_args.args[1])
        for extra in [dict(server='elsewhere'), dict(mouse_write=True), dict(capture={'monitor': 0})]:
            with self.assertRaises(ValueError):
                worker_spec(dict(name='A', prompt='B', **extra))

    def test_retained_model_pipes_cannot_write_across_focus_or_outlive_revocation(self):
        run = self.fast.run
        complete, failed = Mock(), Mock()
        public, private = Mock(), Mock()
        for process in (public, private):
            process.write.return_value = 1
            process.readLine.return_value = b'{"text":"late"}\n'
        with patch('worker_endpoints.QProcess', side_effect=[public, private]):
            first = ModelConnection(run, complete, failed)
            first.submit(self.fast.messages())
            with self.store.privacy.transition(True):
                with self.assertRaises(PermissionError):
                    first.submit(self.fast.messages())
            second = ModelConnection(run, complete, failed)
            second.submit(self.fast.messages())
            self.store.invalidate()
            with self.assertRaises(PermissionError):
                second.submit(self.fast.messages())
            for process in (public, private):
                process.write.assert_called_once()
                process.readyReadStandardOutput.connect.call_args.args[0]()
                process.finished.connect.call_args.args[0]()
        complete.assert_not_called()
        failed.assert_not_called()

    def test_idle_model_test_sends_no_context_or_capture_and_keeps_queued_speech(self):
        app = QApplication.instance() or QApplication([])
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices":[{"message":{"content":"OK"}}]}')

            def log_message(self, *args):
                pass

        server = self.enterContext(ThreadingHTTPServer(('127.0.0.1', 0), Handler))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.enterContext(patch.dict(os.environ, LLAMA_SERVER_URL=f'http://127.0.0.1:{server.server_port}',
                                     no_proxy='127.0.0.1'))
        w = Worker(dict(name='Notes', prompt='Private role', model='example',
                        capture=dict(monitor=0, region=[1, 2, 30, 40])), clock=lambda: self.now)
        self.store.current = lambda request: request.owner == w.owner
        terms = [Terms.parse(dict(kind='capture', **w.spec['capture']))]
        self.store.decide(self.store.propose(terms, w.owner), terms, start=True)
        w.start(self.store.authority.start(w.owner, w.spec))
        w.briefing('Private briefing')
        w.receive('mic', speech('Private speech'))
        w.tick(lambda _: 'data:image/png;base64,sample')
        process = w.model.process
        self.addCleanup(process.waitForFinished, 2000)
        self.addCleanup(w.stop)

        def wait_for_reply():
            deadline = time.monotonic() + 5
            while w.started is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            self.assertIsNone(w.started)
            self.assertFalse(w.error, w.error)

        wait_for_reply()
        self.assertEqual(requests[0]['model'], 'example')
        self.assertNotIn('tools', requests[0])
        self.assertEqual(requests[0]['messages'][-1]['content'][0]['type'], 'image_url')
        self.assertFalse(w.can_probe())
        self.now = 2
        w.probe()
        w.receive('mic', speech('Next turn', key='two'))
        wait_for_reply()
        self.assertTrue(w.probed and w.memory.pending)
        message, = requests[1]['messages']
        self.assertEqual(message['role'], 'user')
        self.assertIsInstance(message['content'], str)
        self.assertNotIn('Private', str(requests[1]))
        self.assertEqual([m['content'] for m in w.messages()],
                         ['Private role', 'Private briefing', 'mic: Private speech', 'OK', 'mic: Next turn'])
        self.assertEqual([m['text'] for m in w.history.latest()[0]], ['Private briefing', 'OK'])
        self.assertEqual(w.health()['output_ms_ago'], 2000)
