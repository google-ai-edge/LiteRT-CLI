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

import os
import pathlib
import re
import sys
import threading
import time
from unittest import mock

from absl.testing import absltest
from litert_cli import runners
from litert_cli.core import runner_process

# A package with a runner, as pip would install it.
_MODULE = """
import os
import time
from litert_cli import runners

class Engine(runners.Engine):
  def audio_speech(self, request):
    text = request["input"]
    print("noise")
    os.write(1, b"more noise\\n")
    if text == "wrong":
      raise ValueError("cannot say this")
    if text == "bug":
      raise KeyError("oops")
    if text == "crash":
      os._exit(3)
    if text == "slow":
      open(os.environ["LOG"], "a").write("started ")
      time.sleep(60)
    yield {"audio": b"", "pid": os.getpid(), **request}
    if text == "long":
      try:
        while True:
          yield {"audio": b""}
      finally:
        open(os.environ["LOG"], "a").write("stopped ")
    if text == "stuck":
      time.sleep(60)
    yield {"audio": request.get("sound", b"") * 2}
  def close(self):
    open(os.environ["LOG"], "a").write("closed ")

class Plain(Engine):
  def audio_speech(self, request):
    return iter([{"audio": b"a"}, {"audio": b"b"}])

class Runner(runners.EngineRunner):
  api_version = 1
  def match(self, model):
    if model in ("mine", "plain", "broken"):
      return runners.ModelInfo(apis={"audio_speech": ()})
  def load(self, model, settings):
    if model == "broken":
      raise runners.Error(f"no weights for {settings}")
    return Plain() if model == "plain" else Engine()
"""


class RunnerProcessTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if not sys.executable:
      self.skipTest("There is no Python program to start.")
    folder = pathlib.Path(self.create_tempdir().full_path)
    (folder / "fake_runner.py").write_text(_MODULE)
    about = folder / "fake_runner-1.0.dist-info"
    about.mkdir()
    (about / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fake-runner\nVersion: 1.0\n"
    )
    (about / "entry_points.txt").write_text(
        f"[{runners.ENTRY_POINT_GROUP}]\nfake = fake_runner:Runner\n"
    )
    self.log = folder / "log"
    self.log.touch()
    path = os.pathsep.join([str(folder), *sys.path])
    self.enterContext(
        mock.patch.dict(os.environ, PYTHONPATH=path, LOG=str(self.log))
    )

  def _start(self, model: str = "mine", **settings):
    process = runner_process.Process(model, runners.Settings(**settings))
    self.addCleanup(process.close)
    process.start()
    return process

  def _ask(self, process: runner_process.Process, text: str, **fields):
    return process.ask("audio_speech", {"input": text, **fields})

  def _pid(self, process: runner_process.Process) -> int:
    return next(iter(list(self._ask(process, "a"))))["pid"]

  def test_requests(self):
    process = self._start()
    odd = {"base64": {"a": "?"}}  # Must not be taken for bytes.
    fields = {"sound": b"\0\xff", "seed": 3, "odd": odd}
    first, second = self._ask(process, "Hi", **fields)
    self.assertNotEqual(first.pop("pid"), os.getpid())
    self.assertEqual(first, {"audio": b"", "input": "Hi", **fields})
    self.assertEqual(second, {"audio": b"\0\xff\0\xff"})

  def test_only_a_failure_loads_the_model_again(self):
    process = self._start()
    pid = self._pid(process)
    with self.assertRaisesRegex(ValueError, "cannot say this"):
      next(self._ask(process, "wrong"))
    self.assertEqual(self._pid(process), pid)
    with self.assertRaisesRegex(runners.Error, "oops"):
      next(self._ask(process, "bug"))
    self.assertNotEqual(self._pid(process), pid)

  def test_closing_the_iterator_stops_the_engine(self):
    process = self._start()
    pieces = self._ask(process, "long")
    pid = next(pieces)["pid"]
    self.assertEqual(next(pieces), {"audio": b""})
    pieces.close()
    self.assertEqual(self.log.read_text(), "stopped ")
    self.assertEqual(self._pid(process), pid)

  def test_a_crash_is_reported_and_the_model_starts_again(self):
    process = self._start()
    with self.assertRaisesRegex(runners.Error, "exit code 3"):
      next(self._ask(process, "crash"))
    self.assertGreater(self._pid(process), 0)

  def test_a_model_that_cannot_be_loaded(self):
    settings = {"accelerator": "gpu", "context_window": 9, "options": {"a": 1}}
    message = re.escape(f"no weights for {runners.Settings(**settings)}")
    with self.assertRaisesRegex(runners.Error, message):
      self._start("broken", **settings)
    with self.assertRaisesRegex(runners.Error, "No runner knows other"):
      self._start("other")

  def test_threads_share_a_model(self):
    process = self._start()
    texts = {}

    def ask(i: int) -> None:
      texts[i] = list(self._ask(process, f"t{i}"))[0]["input"]

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
    for t in threads:
      t.start()
    for t in threads:
      t.join()
    for i in range(8):
      self.assertEqual(texts[i], f"t{i}")

  def test_an_answer_can_be_any_iterator(self):
    process = self._start("plain")
    for _ in range(2):  # The process goes on.
      pieces = list(self._ask(process, "a"))
      self.assertEqual(pieces, [{"audio": b"a"}, {"audio": b"b"}])

  def test_an_engine_that_does_not_stop_is_replaced(self):
    process = self._start()
    pid = self._pid(process)
    with mock.patch.object(runner_process, "_CANCEL_SECONDS", 0.5):
      pieces = self._ask(process, "stuck")
      next(pieces)
      start = time.monotonic()
      pieces.close()
      self.assertNotEqual(self._pid(process), pid)
    self.assertLess(time.monotonic() - start, 30)

  def test_the_model_is_closed(self):
    process = self._start()
    with self.assertRaisesRegex(runners.Error, "oops"):
      next(self._ask(process, "bug"))
    self.assertEqual(self.log.read_text(), "closed ")
    process.start()
    process.close()
    self.assertEqual(self.log.read_text(), "closed closed ")

  def test_start_twice(self):
    process = self._start()
    pid = self._pid(process)
    process.start()
    self.assertEqual(self._pid(process), pid)

  def test_close_during_a_request(self):
    process = self._start()
    errors = []

    def ask() -> None:
      try:
        next(self._ask(process, "slow"))
      except runners.Error as e:
        errors.append(str(e))

    thread = threading.Thread(target=ask)
    thread.start()
    while "started" not in self.log.read_text():
      time.sleep(0.01)
    process.close()
    thread.join(timeout=20)
    self.assertLen(errors, 1)
    self.assertIn("closed", self.log.read_text())

  def test_an_interrupted_request_ends_the_process(self):
    process = self._start()
    pid = self._pid(process)
    with mock.patch.object(process, "_answer", side_effect=KeyboardInterrupt):
      with self.assertRaises(KeyboardInterrupt):
        next(self._ask(process, "old"))
    first, _ = self._ask(process, "new")
    self.assertEqual(first["input"], "new")
    self.assertNotEqual(first["pid"], pid)

  def test_close_frees_the_pipes(self):
    process = self._start()
    child = process._process  # pylint: disable=protected-access
    process.close()
    self.assertTrue(child.stdin.closed and child.stdout.closed)

  def test_an_answer_that_is_not_json(self):
    process = runner_process.Process("mine", runners.Settings())
    process._argv = [sys.executable, "-c", "print('noise')"]  # pylint: disable=protected-access
    with self.assertRaisesRegex(runners.Error, "answer that is wrong"):
      process.start()

  def test_half_an_answer(self):
    process = runner_process.Process("mine", runners.Settings())
    process._argv = [sys.executable, "-c", "print('half', end='')"]  # pylint: disable=protected-access
    with self.assertRaisesRegex(runners.Error, "exit code 0"):
      process.start()

  def test_a_closed_process_does_not_start_again(self):
    process = self._start()
    process.close()
    with self.assertRaisesRegex(runners.Error, "stopping"):
      next(self._ask(process, "a"))


if __name__ == "__main__":
  absltest.main()
