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
import importlib.metadata
import io
import pathlib
import types
from unittest import mock

from absl.testing import absltest
from click import testing
from litert_cli import litert
from litert_cli.commands.run import language_model
from litert_cli.core import models as core_models
from litert_cli.core import runners
from litert_cli.core import utils


class _Model(runners.Model):

  def __init__(self, task: str, log: list[object]):
    self._task = task
    self._log = log

  def run(self, inputs: runners.Inputs) -> runners.Outputs:
    self._log.append(inputs)
    if inputs.options.get("voice") == "nobody":
      raise ValueError("no voice 'nobody'")
    return {
        runners.TRANSCRIPTION: runners.Outputs(text="hello"),
        runners.SPEECH: runners.Outputs(audio=b"RIFF"),
        runners.IMAGE: runners.Outputs(image=b"PNG"),
    }[self._task]

  def close(self) -> None:
    self._log.append("closed")


def _runner(task: str | None, log: list[object], model: str = "org/m"):
  class Fake(runners.Runner):

    def match(self, name: str) -> str | None:
      return task if name == model else None

    def load(self, model: str, accelerator: str | None = None):
      log.append((model, accelerator))
      return _Model(task, log)

  return Fake


class RunnersTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.enterContext(contextlib.chdir(self.dir))
    self.log = []
    self.points = []
    self.enterContext(
        mock.patch.object(
            importlib.metadata, "entry_points", side_effect=self._points
        )
    )
    self.enterContext(mock.patch.dict(runners._BUILTIN, clear=True))  # pylint: disable=protected-access

  def _points(self, group: str):
    return self.points if group == runners.ENTRY_POINT_GROUP else []

  def _install(self, name: str, runner: object) -> None:
    def load():
      if isinstance(runner, Exception):
        raise runner
      return runner

    self.points.append(types.SimpleNamespace(name=name, value="x:y", load=load))

  def _run(self, *args: str, code: int = 0) -> str:
    result = testing.CliRunner().invoke(litert.cli, ["run", "org/m", *args])
    self.assertEqual(result.exit_code, code, result.output)
    return result.output

  def test_the_first_by_name_wins(self):
    self._install("b", _runner("speech", self.log))
    self._install("a", _runner("image", self.log))
    self.assertEqual(runners.find("org/m").name, "a")
    self.assertIsNone(runners.find("org/other"))

  def test_broken_runners_are_left_out(self):
    self._install("a", ImportError("no torch"))
    self._install("b", dict)
    self._install("c", _runner("dance", self.log))
    self._install("d", _runner("speech", self.log))
    with contextlib.redirect_stderr(io.StringIO()) as err:
      self.assertEqual(runners.find("org/m").name, "d")
    for text in ("no torch", "'b'", "unknown task 'dance'"):
      self.assertIn(text, err.getvalue())

  def test_an_installed_runner_comes_before_a_builtin_one(self):
    with (
        mock.patch.dict(runners._BUILTIN, mine="m:C"),  # pylint: disable=protected-access
        mock.patch.object(
            runners, "_builtin", return_value=_runner("image", self.log)
        ),
    ):
      self.assertEqual(runners.find("org/m").name, "mine")
      self._install("z", _runner("speech", self.log))
      self.assertEqual(runners.find("org/m").name, "z")

  def test_transcription(self):
    self._install("a", _runner("transcription", self.log))
    pathlib.Path("a.wav").write_bytes(b"sound")
    args = ("--input=a.wav", "--gpu", "--model-params=language=en")
    self.assertEndsWith(self._run(*args), "hello\n")
    self.assertEqual(
        self.log,
        [
            ("org/m", "gpu"),
            runners.Inputs(audio=b"sound", options={"language": "en"}),
            "closed",
        ],
    )
    self._run("--input=a.wav", "--output=a.txt")
    self.assertEqual(pathlib.Path("a.txt").read_text(), "hello\n")

  def test_speech_and_images_are_written_to_new_files(self):
    for task, name in (("speech", "speech.wav"), ("image", "image.png")):
      with self.subTest(task):
        self.points.clear()
        self._install("a", _runner(task, self.log))
        self.assertIn(f"Wrote {name}", self._run("--prompt=Hi"))
        second = name.replace(".", "-2.")
        self.assertIn(f"Wrote {second}", self._run("--prompt=Hi"))
        self._run("--prompt=Hi", "--output=x", "--model-params=seed=3")
        self.assertNotEmpty(pathlib.Path("x").read_bytes())
        self.assertEqual(self.log[-2].options, {"seed": 3})

  def test_wrong_requests(self):
    self._install("a", _runner("speech", self.log))
    for args, code, message in (
        ((), 2, "Give it a text"),
        (("--input=a.wav",), 2, "Give it a text"),
        (("--prompt=Hi", "--iterations=2"), 2, "--iterations: not for"),
        (("--prompt=Hi", "--cpu", "--gpu"), 2, "Choose one"),
        (("--prompt=Hi", "--output=no/x.wav"), 1, "No such folder"),
        (("--prompt=Hi", "--output="), 2, "--output is empty"),
        (("--prompt=Hi", "--model-params=seed"), 2, "like name=value"),
        (("--prompt=Hi", "--model-params==1"), 2, "like name=value"),
    ):
      with self.subTest(args):
        self.assertIn(message, self._run(*args, code=code))
    self.assertEmpty(self.log)
    output = self._run("--prompt=Hi", "--model-params=voice=nobody", code=1)
    self.assertIn("no voice 'nobody'", output)
    self.assertEqual(self.log[-1], "closed")
    self.points.clear()
    self._install("a", _runner("transcription", self.log))
    self.assertIn("--input speech.wav", self._run(code=2))
    self.assertIn("Cannot read", self._run("--input=no.wav", code=1))

  def test_an_answer_that_is_missing(self):
    self._install("a", _runner("speech", self.log))
    with mock.patch.object(_Model, "run", return_value=runners.Outputs()):
      output = self._run("--prompt=Hi", code=1)
    self.assertIn("'a' gave no answer", output)
    self.assertFalse(pathlib.Path("speech.wav").exists())

  def test_a_model_in_the_cache_with_tflite_files(self):
    self._install("a", _runner("speech", self.log))
    with mock.patch.object(
        core_models,
        "resolve_model_reference",
        return_value=("/cache/org__m/m.tflite", "org/m"),
    ):
      self.assertIn("Wrote speech.wav", self._run("--prompt=Hi"))

  def test_only_the_answer_is_printed_for_a_model_in_the_cache(self):
    (self.dir / "a.wav").write_bytes(b"sound")
    self._install("a", _runner("transcription", self.log))
    with mock.patch.object(
        core_models,
        "resolve_model_reference",
        return_value=("/cache/org__m", "org/m"),
    ):
      self.assertEqual(self._run("--input=a.wav"), "hello\n")

  def test_warnings_are_shown(self):
    self._install("a", ImportError("no torch"))
    self._install("b", _runner("speech", self.log))
    calls = mock.Mock()
    with (
        mock.patch.object(utils, "enable_quiet_mode", calls.quiet),
        mock.patch.object(utils, "restore_stderr", calls.loud),
        mock.patch.object(runners, "_load_class", calls.load),
        mock.patch.object(language_model, "find", return_value=None),
    ):
      calls.load.return_value.match.return_value = None
      self._run(code=1)
    names = [c[0] for c in calls.method_calls]
    self.assertLess(names.index("loud"), names.index("load"))

  def test_other_models_are_not_asked(self):
    self._install("a", ImportError("asked"))
    result = testing.CliRunner().invoke(litert.cli, ["run", "no.tflite"])
    self.assertEqual(result.exit_code, 1)
    self.assertNotIn("asked", result.output)
    result = testing.CliRunner().invoke(
        litert.cli, ["run", "no.tflite", "--output=x"]
    )
    self.assertIn("--output is for", result.output)


if __name__ == "__main__":
  absltest.main()
