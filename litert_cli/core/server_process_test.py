# Copyright 2026 The LiteRT CLI Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

import contextlib
import http.client
import io
import os
import signal
import sys
import tempfile
import threading
import time
from unittest import mock

from absl.testing import absltest
from litert_cli import runners
from litert_cli.core import server_process

# Says who it is. The first answers are errors, as if a model was loading.
_PROGRAM = """
import http.server, os, sys
class Handler(http.server.BaseHTTPRequestHandler):
  left = 2
  def do_GET(self):
    if self.path == "/health":
      Handler.left -= 1
    good = Handler.left < 0 and os.environ["NAME"] == "own"
    self.send_response(200 if good else 503)
    self.end_headers()
    self.wfile.write(str(os.getpid()).encode())
  def log_message(self, *args):
    pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


class _Runner(runners.ServerRunner):

  def __init__(self, program: str = _PROGRAM):
    self.program = program
    self.asked = []

  def match(self, model: str) -> runners.ModelInfo | None:
    return runners.ModelInfo(apis={"chat_completions": ()})

  def server(
      self, model: str, port: int, settings: runners.Settings
  ) -> runners.Server:
    self.asked.append((model, port, settings))
    if model == "broken":
      raise runners.Error("no weights")
    if model == "gone":
      return runners.Server(["/no/such/program"])
    return runners.Server(
        [sys.executable, "-c", self.program, str(port)],
        env={"NAME": "own"},
        ready_path="/health",
        ready_timeout=1 if model == "never" else 60,
    )


class ServerProcessTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if not sys.executable:
      self.skipTest("There is no Python program to start.")

  def _server(self, model: str = "org/m", runner=None, **settings):
    server = server_process.ServerProcess(
        model, runner or _Runner(), runners.Settings(**settings)
    )
    self.addCleanup(server.close)
    return server

  def _pid(self, port: int) -> int:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    self.addCleanup(connection.close)
    connection.request("GET", "/")
    answer = connection.getresponse()
    self.assertEqual(answer.status, 200)
    return int(answer.read())

  def test_it_starts_once_and_again_after_a_crash(self):
    runner = _Runner()
    server = self._server(runner=runner, accelerator="gpu")
    port = server.start()
    self.assertEqual(server.start(), port)
    self.assertEqual(runner.asked, [("org/m", port, runners.Settings("gpu"))])
    pid = self._pid(port)
    os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 20
    while len(runner.asked) == 1 and time.monotonic() < deadline:
      port = server.start()
    self.assertNotEqual(self._pid(port), pid)

  def test_programs_that_do_not_start(self):
    for model, program, message in (
        ("broken", "", "no weights"),
        ("gone", "", "Cannot start /no/such/program"),
        ("org/m", "raise SystemExit(3)", "org/m ended with exit code 3"),
    ):
      with self.subTest(message):
        with self.assertRaisesRegex(runners.Error, message):
          self._server(model, runner=_Runner(program)).start()

  def test_a_program_that_is_never_ready_is_ended(self):
    log = self.enterContext(tempfile.NamedTemporaryFile("r"))
    program = _PROGRAM.replace("Handler.left < 0", "False")
    program = f"import os; open({log.name!r}, 'w').write(str(os.getpid()))\n{program}"
    server = self._server("never", runner=_Runner(program))
    with (
        mock.patch.object(server_process, "_PATIENCE", 0),
        contextlib.redirect_stderr(io.StringIO()) as hint,
        self.assertRaisesRegex(runners.Error, "not ready after 1 s"),
    ):
      server.start()
    self.assertRegex(hint.getvalue(), "waiting for never: http.*/health")
    with self.assertRaises(ProcessLookupError):
      os.kill(int(log.read()), 0)

  def test_close_also_ends_a_program_that_starts(self):
    runner = _Runner("import time; time.sleep(60)")
    server = self._server(runner=runner)
    errors = []

    def start():
      try:
        server.start()
      except runners.Error as e:
        errors.append(str(e))

    thread = threading.Thread(target=start)
    thread.start()
    while not runner.asked:
      time.sleep(0.01)
    server.close()
    thread.join(20)
    self.assertLen(errors, 1)
    with self.assertRaisesRegex(runners.Error, "stopping"):
      server.start()
    self.assertLen(runner.asked, 1)


if __name__ == "__main__":
  absltest.main()
