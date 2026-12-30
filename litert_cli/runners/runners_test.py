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
import sys
import types
from unittest import mock

from absl.testing import absltest
import click
from click import testing
from litert_cli import litert
from litert_cli import runners
from litert_cli.commands.run import language_model
from litert_cli.commands.run import with_runner
from litert_cli.core import models as core_models
from litert_cli.core import utils


class _Engine(runners.Engine):

  def __init__(self, log: list[object]):
    self._log = log

  def audio_transcriptions(self, request):
    self._log.append(request)
    yield {"text": " hel"}
    yield {"text": "lo"}

  def audio_speech(self, request):
    self._log.append(request)
    if request.get("voice") == "nobody":
      raise ValueError("no voice 'nobody'")
    if request["input"] != "silence":
      yield {"audio": b"\1\0", "sample_rate": 8000}

  def chat_completions(self, request):
    self._log.append(request)
    yield {"content": "Hel"}
    yield {"content": "lo"}
    yield {"finish_reason": "length"}

  def images_generations(self, request):
    self._log.append(request)
    yield {"image": b"PNG"}

  def close(self) -> None:
    self._log.append("closed")


def _runner(api: str | None, log: list[object], version: int = 1):
  class Fake(runners.EngineRunner):
    api_version = version

    def match(self, model: str) -> runners.ModelInfo | None:
      if api is None or model != "org/m":
        return None
      return runners.ModelInfo(
          apis={api: ["language", "seed", "voice"]}, settings=["weights"]
      )

    def load(self, model: str, settings: runners.Settings) -> runners.Engine:
      log.append((model, settings))
      return _Engine(log)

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

  def test_mistakes_of_authors(self):
    class Engine(runners.Engine):
      """Each method has another mistake."""

      def audio_transcriptions(self, request):
        return "hello"

      def audio_speech(self, request):
        yield b"sound"

      def chat_completions(self, request):
        yield {"text": "secret"}

    for api, message in (
        ("audio_transcriptions", "yield its answer in pieces, not return a str"),
        ("audio_speech", "dicts with audio, not a bytes"),
        ("chat_completions", "or usage, not a dict with text"),
        ("images_generations", "Engine has no method images_generations"),
    ):
      with self.subTest(api):
        self.points.clear()
        runner = _runner(api, self.log)
        with mock.patch.object(runner, "load", return_value=Engine()):
          self._install("a", runner)
          match = runners.find("org/m")
          with self.assertRaisesRegex(TypeError, message):
            engine = runners.load(match, "org/m", runners.Settings())
            list(runners.ask(engine, api, {}))

  def test_an_engine_that_cannot_be_used_is_closed(self):
    log = self.log

    class Empty(runners.Engine):

      def close(self):
        log.append("closed")

    info = runners.ModelInfo({"audio_speech": ()})
    for engine, message in (
        (Empty(), "has no method audio_speech"),
        (object(), "not a object"),
    ):
      runner = mock.Mock(**{"load.return_value": engine})
      match = runners.Match("a", runner, info)
      with self.assertRaisesRegex(TypeError, message):
        runners.load(match, "org/m", runners.Settings())
    self.assertEqual(self.log, ["closed"])

  def test_methods_are_looked_up_as_they_are_called(self):
    class Bound(runners.Engine):

      def __init__(self):
        self.audio_speech = lambda request: iter(())

    class Without(_Engine):
      audio_speech = None

    info = runners.ModelInfo({"audio_speech": ()})
    for engine, good in ((Bound(), True), (Without(self.log), False)):
      runner = mock.Mock(**{"load.return_value": engine})
      match = runners.Match("a", runner, info)
      with self.subTest(good):
        if good:
          runners.load(match, "org/m", runners.Settings())
          continue
        with self.assertRaisesRegex(TypeError, "has no method audio_speech"):
          runners.load(match, "org/m", runners.Settings())

  def test_an_answer_can_be_any_iterator(self):
    engine = mock.Mock(**{"audio_speech.return_value": iter([{"audio": b"a"}])})
    answer = runners.ask(engine, "audio_speech", {})
    self.assertEqual(list(answer), [{"audio": b"a"}])

  def test_the_first_by_name_wins(self):
    self._install("b", _runner("audio_speech", self.log))
    self._install("a", _runner("images_generations", self.log))
    self.assertEqual(runners.find("org/m").name, "a")
    self.assertIsNone(runners.find("org/other"))

  def test_broken_runners_are_left_out(self):
    self._install("a", ImportError("no torch"))
    self._install("b", dict)
    self._install("c", _runner("dance", self.log))
    self._install("d", _runner("audio_speech", self.log, version=0))
    self._install("e", _runner("audio_speech", self.log))
    with contextlib.redirect_stderr(io.StringIO()) as err:
      self.assertEqual(runners.find("org/m").name, "e")
    for text in (
        "no torch",
        "'b'",
        "no known API among ['dance']",
        "__init__.py:",
        "needs `api_version = 1`",
    ):
      self.assertIn(text, err.getvalue())

  def test_a_runner_for_another_version_is_left_out(self):
    self._install("a", _runner("audio_speech", self.log, version=2))
    self._install("b", _runner("audio_speech", self.log))
    with contextlib.redirect_stderr(io.StringIO()) as err:
      self.assertEqual(runners.find("org/m").name, "b")
    self.assertIn("made for version 2", err.getvalue())

  def test_apis_of_a_later_version_are_left_out(self):
    runner = _runner("audio_speech", self.log)
    info = runners.ModelInfo(apis={"videos": (), "audio_speech": ()})
    with mock.patch.object(runner, "match", return_value=info):
      self._install("a", runner)
      self.assertEqual(list(runners.find("org/m").info.apis), ["audio_speech"])

  def test_a_runner_with_a_server(self):
    class Server(runners.ServerRunner):
      api_version = 1

      def match(self, model: str) -> runners.ModelInfo | None:
        return runners.ModelInfo(apis={"videos": ()})  # Only the server knows.

      def server(self, model, port, settings):
        raise AssertionError("not to be started")

    self._install("a", Server)
    self.assertEqual(runners.find("org/m").name, "a")
    self.assertIn("litert serve org/m", self._run("--prompt=Hi", code=1))
    for bad in (0, -1, True, 1.0, 1.5, float("nan"), "2"):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          runners.Server(["x"], max_concurrent=bad)  # type: ignore[arg-type]

  def test_embeddings_runner_directs_to_serve(self):
    self._install("a", _runner(runners.EMBEDDINGS, self.log))
    for args in ((), ("--prompt=Hi",)):
      with self.subTest(args):
        self.assertIn("litert serve org/m", self._run(*args, code=1))
    self.assertEmpty(self.log)

  def test_an_installed_runner_comes_before_a_builtin_one(self):
    with (
        mock.patch.dict(runners._BUILTIN, mine="m:C"),  # pylint: disable=protected-access
        mock.patch.object(
            runners,
            "_builtin",
            return_value=_runner("images_generations", self.log),
        ),
    ):
      self.assertEqual(runners.find("org/m").name, "mine")
      self._install("z", _runner("audio_speech", self.log))
      self.assertEqual(runners.find("org/m").name, "z")

  def test_transcription(self):
    self._install("a", _runner("audio_transcriptions", self.log))
    pathlib.Path("a.wav").write_bytes(b"sound")
    args = ("--input=a.wav", "--gpu", "--model-params=language=en")
    output = self._run(*args, "--model-params=weights=int8")
    self.assertEndsWith(output, "hello\n")
    self.assertEqual(
        self.log,
        [
            ("org/m", runners.Settings("gpu", options={"weights": "int8"})),
            {"file": b"sound", "language": "en"},
            "closed",
        ],
    )
    self._run("--input=a.wav", "--output=a.txt")
    self.assertEqual(pathlib.Path("a.txt").read_text(), "hello\n")

  def test_speech_and_images_are_written_to_new_files(self):
    for api, name in (
        ("audio_speech", "speech.wav"),
        ("images_generations", "image.png"),
    ):
      with self.subTest(api):
        self.points.clear()
        self._install("a", _runner(api, self.log))
        self.assertIn(f"Wrote {name}", self._run("--prompt=Hi"))
        second = name.replace(".", "-2.")
        self.assertIn(f"Wrote {second}", self._run("--prompt=Hi"))
        self._run("--prompt=Hi", "--output=x", "--model-params=seed=3")
        self.assertNotEmpty(pathlib.Path("x").read_bytes())
        self.assertEqual(self.log[-2]["seed"], 3)

  def test_options_cannot_replace_the_input(self):
    self._install("a", _runner("audio_transcriptions", self.log))
    pathlib.Path("a.wav").touch()
    args = ("--input=a.wav", "--model-params=file=1")
    self.assertIn("cannot set file", self._run(*args, code=2))
    self.assertEmpty(self.log)

  def test_chat(self):
    self._install("a", _runner("chat_completions", self.log))
    output = self._run("--prompt=Hi", "--model-params=seed=3")
    self.assertStartsWith(output, "Hello\n")
    self.assertIn("cut off", output)
    messages = [{"role": "user", "content": "Hi"}]
    self.assertEqual(self.log[1], {"messages": messages, "seed": 3})
    self.assertIn("Wrote a.txt", self._run("--prompt=Hi", "--output=a.txt"))
    self.assertEqual(pathlib.Path("a.txt").read_text(), "Hello\n")
    self.assertIn("chats. Give it a text", self._run(code=2))

  def test_chat_without_a_prompt(self):
    self._install("a", _runner("chat_completions", self.log))
    self._run(code=2)  # Nobody is there to chat with.
    lines = ["Hi", " ", "Again", EOFError]
    with (
        mock.patch.object(with_runner.sys, "stdin") as stdin,
        mock.patch.object(with_runner, "input", create=True, side_effect=lines),
        contextlib.redirect_stdout(io.StringIO()) as output,
    ):
      stdin.isatty.return_value = True
      with_runner.run(
          runners.find("org/m"), "org/m", (), None, None, (), {"seed": "3"}, ()
      )
    self.assertStartsWith(output.getvalue(), "Hello\nHello\n")
    first, second = self.log[1:3]
    self.assertEqual(first["seed"], 3)
    self.assertEqual(
        [m["content"] for m in second["messages"]], ["Hi", "Hello", "Again"]
    )
    self.assertEqual(self.log[-1], "closed")

  def test_only_the_answers_of_a_chat_go_to_a_file(self):
    self._install("a", _runner("chat_completions", self.log))
    stdin = io.StringIO("Hi\nAgain\n")
    stdin.isatty = lambda: True
    with (
        mock.patch.object(sys, "stdin", stdin),
        contextlib.redirect_stdout(io.StringIO()) as output,
        contextlib.redirect_stderr(io.StringIO()) as messages,
    ):
      with_runner.run(
          runners.find("org/m"), "org/m", (), None, None, (), {}, ()
      )
    self.assertEqual(output.getvalue(), "Hello\nHello\n")
    self.assertEqual(messages.getvalue().count("> "), 3)

  def test_options_of_a_chat_are_checked_before_the_model_is_loaded(self):
    self._install("a", _runner("chat_completions", self.log))
    match = runners.find("org/m")
    with mock.patch.object(with_runner.sys, "stdin") as stdin:
      stdin.isatty.return_value = True
      for option, message in (
          ({"seed": "abc"}, "seed has the wrong type"),
          ({"stop": "x"}, "does not know stop"),
          ({"messages": "x"}, "cannot set messages"),
      ):
        with self.subTest(option):
          with self.assertRaisesRegex(click.ClickException, message):
            with_runner.run(match, "org/m", (), None, None, (), option, ())
    self.assertEmpty(self.log)

  def test_wrong_requests(self):
    self._install("a", _runner("audio_speech", self.log))
    for args, code, message in (
        ((), 2, "Give it a text"),
        (("--input=a.wav",), 2, "Give it a text"),
        (("--prompt=Hi", "--iterations=2"), 2, "--iterations: not for"),
        (("--prompt=Hi", "--cpu", "--gpu"), 2, "Choose one"),
        (("--prompt=Hi", "--output=no/x.wav"), 1, "No such folder"),
        (("--prompt=Hi", "--output="), 2, "--output is empty"),
        (("--prompt=Hi", "--model-params=seed"), 2, "like name=value"),
        (("--prompt=Hi", "--model-params==1"), 2, "like name=value"),
        (("--prompt=Hi", "--model-params=x=1"), 1, "It knows: language, seed"),
    ):
      with self.subTest(args):
        self.assertIn(message, self._run(*args, code=code))
    self.assertEmpty(self.log)
    output = self._run("--prompt=Hi", "--model-params=voice=nobody", code=1)
    self.assertIn("no voice 'nobody'", output)
    self.assertEqual(self.log[-1], "closed")
    self.points.clear()
    self._install("a", _runner("audio_transcriptions", self.log))
    self.assertIn("--input speech.wav", self._run(code=2))
    self.assertIn("Cannot read", self._run("--input=no.wav", code=1))

  def test_an_answer_that_is_missing(self):
    self._install("a", _runner("audio_speech", self.log))
    self.assertIn("gave no audio", self._run("--prompt=silence", code=1))
    self.assertFalse(pathlib.Path("speech.wav").exists())

  def test_a_model_in_the_cache_with_tflite_files(self):
    self._install("a", _runner("audio_speech", self.log))
    with mock.patch.object(
        core_models,
        "resolve_model_reference",
        return_value=("/cache/org__m/m.tflite", "org/m"),
    ):
      self.assertIn("Wrote speech.wav", self._run("--prompt=Hi"))

  def test_only_the_answer_is_printed_for_a_model_in_the_cache(self):
    (self.dir / "a.wav").write_bytes(b"sound")
    self._install("a", _runner("audio_transcriptions", self.log))
    with mock.patch.object(
        core_models,
        "resolve_model_reference",
        return_value=("/cache/org__m", "org/m"),
    ):
      self.assertEqual(self._run("--input=a.wav"), "hello\n")

  def test_warnings_are_shown(self):
    self._install("a", ImportError("no torch"))
    self._install("b", _runner("audio_speech", self.log))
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
