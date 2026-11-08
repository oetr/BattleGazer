from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
import unittest
from urllib.request import Request

from agent_control import AgentStopped, ModelRequests


class AgentControlTests(unittest.TestCase):
    def test_stop_closes_blocked_model_work_and_requires_reenable(self) -> None:
        started = Event()
        disconnected = Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/blocked":
                    started.set()
                    while self.connection.recv(4096):
                        pass
                    disconnected.set()
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ready")

            def log_message(self, *args):
                pass

        def check():
            if started.is_set():
                raise AgentStopped()

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.daemon_threads = True
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                requests = ModelRequests(check)
                url = f"http://127.0.0.1:{server.server_port}"
                with self.assertRaises(AgentStopped):
                    requests.read(Request(url + "/blocked"), timeout=5)
                self.assertTrue(disconnected.wait(2))
                with self.assertRaises(AgentStopped):
                    requests.read(Request(url + "/ready"), timeout=5)
                started.clear()
                self.assertEqual(requests.read(Request(url + "/ready"), timeout=5), b"ready")
            finally:
                server.shutdown()
                thread.join()
