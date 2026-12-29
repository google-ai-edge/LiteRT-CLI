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
import sys
import threading
import time
from unittest import mock

from absl.testing import absltest
from litert_cli.core import runner_process
from litert_cli.core import runners

# A package with a runner, as pip would install it.
_MODULE = """
import os
import time
from litert_cli.core import runners

class Model(runners.Model):
  def run(self, inputs):
    print("noise")
    os.write(1, b"more noise\\n")
    if inputs.text == "wrong":
      raise ValueError("cannot say this")
    if inputs.text == "bug":
      raise KeyError("oops")
    if inputs.text == "crash":
      os._exit(3)
    if inputs.text == "nothing":
      return runners.Outputs()
    if inputs.text == "slow":
      open(os.environ["LOG"], "a").write("started ")
      time.sleep(60)
    return runners.Outputs(
        text=f"{os.getpid()} {inputs.text} {inputs.options}",
        audio=(inputs.audio or b"") * 2,
    )
  def close(self):
    open(os.environ["LOG"], "a").write("closed ")

class Runner(runners.Runner):
  def match(self, model):
    return "speech" if model in ("mine", "broken") else None
  def load(self, model, accelerator=None):
    if model == "broken":
      raise runners.Error(f"no weights for {accelerator}")
    return Model()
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

  def _start(self, model: str = "mine", accelerator: str | None = None):
    process = runner_process.Process(model, accelerator)
    self.addCleanup(process.close)
    process.start()
    return process

  def test_requests(self):
    process = self._start()
    answer = process.run(
        runners.Inputs(text="Hi", audio=b"\0\xff", options={"seed": 3})
    )
    pid, text = answer.text.split(" ", 1)
    self.assertNotEqual(int(pid), os.getpid())
    self.assertEqual(text, "Hi {'seed': 3}")
    self.assertEqual(answer.audio, b"\0\xff\0\xff")
    self.assertIsNone(answer.image)

  def test_only_a_failure_loads_the_model_again(self):
    process = self._start()
    pid = process.run(runners.Inputs(text="a")).text.split()[0]
    with self.assertRaisesRegex(ValueError, "cannot say this"):
      process.run(runners.Inputs(text="wrong"))
    self.assertStartsWith(process.run(runners.Inputs(text="a")).text, pid)
    with self.assertRaisesRegex(runners.Error, "oops"):
      process.run(runners.Inputs(text="bug"))
    self.assertNotIn(pid, process.run(runners.Inputs(text="a")).text)

  def test_a_crash_is_reported_and_the_model_starts_again(self):
    process = self._start()
    with self.assertRaisesRegex(runners.Error, "exit code 3"):
      process.run(runners.Inputs(text="crash"))
    self.assertIn("a {}", process.run(runners.Inputs(text="a")).text)

  def test_a_model_that_cannot_be_loaded(self):
    for args, message in (
        (("broken", "gpu"), "no weights for gpu"),
        (("other",), "No runner knows other"),
    ):
      with self.assertRaisesRegex(runners.Error, message):
        self._start(*args)

  def test_threads_share_a_model(self):
    process = self._start()
    texts = {}

    def ask(i: int) -> None:
      texts[i] = process.run(runners.Inputs(text=f"t{i}")).text

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
    for t in threads:
      t.start()
    for t in threads:
      t.join()
    for i in range(8):
      self.assertIn(f" t{i} ", texts[i])

  def test_the_model_is_closed(self):
    process = self._start()
    with self.assertRaisesRegex(runners.Error, "oops"):
      process.run(runners.Inputs(text="bug"))
    self.assertEqual(self.log.read_text(), "closed ")
    process.start()
    process.close()
    self.assertEqual(self.log.read_text(), "closed closed ")

  def test_start_twice(self):
    process = self._start()
    pid = process.run(runners.Inputs(text="a")).text.split()[0]
    process.start()
    self.assertStartsWith(process.run(runners.Inputs(text="a")).text, pid)

  def test_close_during_a_request(self):
    process = self._start()
    errors = []

    def ask() -> None:
      try:
        process.run(runners.Inputs(text="slow"))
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

  def test_no_answer(self):
    process = self._start()
    with self.assertRaisesRegex(runners.Error, "gave no answer"):
      process.run(runners.Inputs(text="nothing"))

  def test_an_interrupted_request_ends_the_process(self):
    process = self._start()
    pid = process.run(runners.Inputs(text="a")).text.split()[0]
    with mock.patch.object(process, "_answer", side_effect=KeyboardInterrupt):
      with self.assertRaises(KeyboardInterrupt):
        process.run(runners.Inputs(text="old"))
    text = process.run(runners.Inputs(text="new")).text
    self.assertIn(" new ", text)
    self.assertNotIn(pid, text)

  def test_close_frees_the_pipes(self):
    process = self._start()
    child = process._process  # pylint: disable=protected-access
    process.close()
    self.assertTrue(child.stdin.closed and child.stdout.closed)

  def test_an_answer_that_is_not_json(self):
    process = runner_process.Process("mine")
    process._argv = [sys.executable, "-c", "print('noise')"]  # pylint: disable=protected-access
    with self.assertRaisesRegex(runners.Error, "answer that is wrong"):
      process.start()

  def test_half_an_answer(self):
    process = runner_process.Process("mine")
    process._argv = [sys.executable, "-c", "print('half', end='')"]  # pylint: disable=protected-access
    with self.assertRaisesRegex(runners.Error, "exit code 0"):
      process.start()

  def test_a_closed_process_does_not_start_again(self):
    process = self._start()
    process.close()
    with self.assertRaisesRegex(runners.Error, "stopping"):
      process.run(runners.Inputs(text="a"))


if __name__ == "__main__":
  absltest.main()
