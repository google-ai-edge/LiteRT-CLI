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

"""Runners: plugins that bring models to `litert run` and `litert serve`.

This interface is experimental and may change.

A package adds a runner with an entry point:

  [project.entry-points."litert_cli.runners"]
  my-runner = "my_package:MyRunner"   # a subclass of EngineRunner

After `pip install my-package`, its models work. No code of LiteRT CLI has to
change. This is a whole runner:

  class MyEngine(runners.Engine):

    def audio_speech(self, request):
      yield {"audio": speak(request["input"]), "sample_rate": 24000}

  class MyRunner(runners.EngineRunner):
    api_version = 1

    def match(self, model):
      if model == "my-org/my-model":
        return runners.ModelInfo(apis={"audio_speech": ()})

    def load(self, model, settings):
      return MyEngine()

The names are those of the OpenAI API: `/v1/audio/speech` is `audio_speech`, and
its requests have the same fields. An engine has the methods for what its model
can do. LiteRT CLI does the rest: options, files, HTTP, and a process for each
model.

If a package has a server with the OpenAI API already, it needs no engine. A
`ServerRunner` with the command that starts the server is enough. Its models
work in `litert serve` only.
"""

from __future__ import annotations

import abc
from collections.abc import Collection, Iterator, Mapping, Sequence
import dataclasses
import importlib
import importlib.metadata
import traceback
from typing import Any

import click

ENTRY_POINT_GROUP = "litert_cli.runners"

# The version of this interface. It changes only if runners have to change. New
# methods, fields and APIs that a runner can leave out do not change it.
API_VERSION = 1

CHAT_COMPLETIONS = "chat_completions"
AUDIO_TRANSCRIPTIONS = "audio_transcriptions"
AUDIO_SPEECH = "audio_speech"
IMAGES_GENERATIONS = "images_generations"
EMBEDDINGS = "embeddings"
# What LiteRT CLI has, each with the field that a request always has.
APIS = {
    CHAT_COMPLETIONS: "messages",
    AUDIO_TRANSCRIPTIONS: "file",
    AUDIO_SPEECH: "input",
    IMAGES_GENERATIONS: "prompt",
    EMBEDDINGS: "input",
}

# The fields of a piece of an answer. Each piece has at least one of them.
_PIECES = {
    CHAT_COMPLETIONS: (
        "content",
        "reasoning_content",
        "tool_calls",
        "audio",
        "finish_reason",
        "usage",
    ),
    AUDIO_TRANSCRIPTIONS: ("text",),
    AUDIO_SPEECH: ("audio",),
    IMAGES_GENERATIONS: ("image",),
    EMBEDDINGS: ("embedding",),
}

# Runners of LiteRT CLI itself, as "module:class" by name.
_BUILTIN = {
    "omni": "litert_cli.runners.omni:OmniRunner",
    "tensor-api": "litert_cli.runners.tensor_api:TensorApiRunner",
}


class Error(Exception):
  """A model could not be loaded or has failed. The user sees the message."""


@dataclasses.dataclass(frozen=True)
class ModelInfo:
  """What a runner says about a model, before it is loaded.

  Attributes:
    apis: The APIs that the model has, by the names of the methods of `Engine`.
      Each with the fields of a request that it understands, besides the one
      that is always there. They can be fields that OpenAI does not have, such
      as `steps`. Other fields are an error for the user, so that nothing is
      ignored in silence. If several APIs fit what a user gives to `litert run`,
      it takes the first one.
    settings: Names of further settings for loading the model, which come in
      `Settings.options`.
    served_name: Optional default model ID to expose in `litert serve` for an
      `EngineRunner` (for example, a short name like `"minicpm-o-5.5"` when
      matching a local file path). Overridden by `--served-model-name`.
      Not supported for `ServerRunner`.
  """

  apis: Mapping[str, Collection[str]]
  settings: Collection[str] = ()
  served_name: str | None = None


@dataclasses.dataclass(frozen=True)
class Settings:
  """How the user wants a model to be loaded.

  Attributes:
    accelerator: "cpu", "gpu" or "npu", or None if the runner should choose.
    context_window: Longest conversation in tokens, or None for the default.
    options: Those of `ModelInfo.settings` that the user has set.
  """

  accelerator: str | None = None
  context_window: int | None = None
  options: Mapping[str, str | int | float] = dataclasses.field(
      default_factory=dict
  )


class Engine:
  """A loaded model. It gets one request at a time.

  There is a method for each API; a subclass has those that `ModelInfo.apis`
  names. All take a request with the field names of the OpenAI API and yield the
  answer in one or more pieces, as soon as they are there:

    method                fields always there   a piece
    chat_completions      messages: list        see there
    audio_transcriptions  file: bytes           text: str
    audio_speech          input: str            audio: bytes, sample_rate: int
    images_generations    prompt: str           image: bytes, a PNG file

  The texts of all pieces together are the answer. So is the audio, which has
  one channel and 16 bits, little-endian, without the header of a file.

  Whoever closes the iterator early does not want the rest. The engine should
  stop then, and be ready for the next request.

  They raise ValueError if the request is wrong; the engine can be used again.
  They raise Error if the engine has failed. It is closed then, and
  `litert serve` loads the model again for the next request.
  """

  def chat_completions(
      self, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    """Yields the next answer in a conversation.

    A piece has some of these fields, as in the API:

      content            a text
      reasoning_content  a text: what the model thinks before it answers
      tool_calls         a list of {"function": {"name": ..., "arguments": ...}}
                         with the arguments as JSON text, each call complete
      audio              bytes of 16-bit mono little-endian PCM speech output
      sample_rate        int sample rate in Hz accompanying `audio`
      finish_reason      "stop", also after tool calls, or "length" if the
                         answer was cut off
      usage              {"prompt_tokens": ..., "completion_tokens": ...}

    The last two come with the last piece.

    The content of a message is always there, as a text. If `ModelInfo.apis`
    names `image_url` or `input_audio` among the fields, it can also be a list
    of parts with those. There is one name for each thing: `max_tokens` comes as
    `max_completion_tokens`, and the role `developer` as `system`.

    Args:
      request: `messages`, and those of the other fields that the runner names,
        such as `tools`, `response_format` and `max_completion_tokens`.
    """
    raise NotImplementedError

  def audio_transcriptions(
      self, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    raise NotImplementedError

  def audio_speech(
      self, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    raise NotImplementedError

  def images_generations(
      self, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    raise NotImplementedError

  def embeddings(
      self, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    """Yields one `{"embedding": [float, ...]}` piece per item in `input`.

    `input` is always a non-empty list of strings. The last piece may include
    `usage: {"prompt_tokens": int}`.
    """
    raise NotImplementedError

  def close(self) -> None:
    """Frees what the engine holds."""


class Runner(abc.ABC):
  """Knows some models. An `EngineRunner` or a `ServerRunner`.

  It is made without arguments.

  Attributes:
    api_version: The version of this interface that the runner is made for, as a
      number and not as `API_VERSION`. A runner for another version is not used.
  """

  api_version: int = 0

  @abc.abstractmethod
  def match(self, model: str) -> ModelInfo | None:
    """Returns what the model can do, or None if this runner does not know it.

    This is asked for every model, so it must be fast and must not download
    anything or import large packages.

    Args:
      model: What the user gave: a Hugging Face repo id, a path or a name.
    """


class EngineRunner(Runner):
  """Loads its models as an `Engine`."""

  @abc.abstractmethod
  def load(self, model: str, settings: Settings) -> Engine:
    """Loads a model that `match` knows. May download it first.

    Args:
      model: As for `match`.
      settings: How to load it.

    Raises:
      Error: If that does not work.
    """


@dataclasses.dataclass(frozen=True)
class Server:
  """How to start a server.

  Attributes:
    command: The program and its arguments. It must stay in the foreground and
      end when it gets SIGTERM.
    env: Variables to add to its environment.
    ready_path: Answers with an error 5xx, or not at all, until the server can
      take requests.
    ready_timeout: Seconds that this may take, with a download if the server
      does one. The server is ended after that.
    max_concurrent: Maximum requests forwarded to this server at once, or None
      for no limit (for example, a server that handles its own queuing).
  """

  command: Sequence[str]
  env: Mapping[str, str] = dataclasses.field(default_factory=dict)
  ready_path: str = "/v1/models"
  ready_timeout: float = 1800
  max_concurrent: int | None = None

  def __post_init__(self) -> None:
    if self.max_concurrent is not None and (
        isinstance(self.max_concurrent, bool)
        or not isinstance(self.max_concurrent, int)
        or self.max_concurrent < 1
    ):
      raise ValueError("max_concurrent must be a positive integer or None.")


class ServerRunner(Runner):
  """Has a program for its models that is a server with the OpenAI API.

  `litert serve` starts one for each model and hands it the requests for that
  model as clients send them, on any path. So the server must know the model by
  the name that the user gave. It has to refuse what it cannot do; the fields in
  `ModelInfo.apis` are not used.
  """

  @abc.abstractmethod
  def server(self, model: str, port: int, settings: Settings) -> Server:
    """Returns how to start the server. May download the model first.

    Args:
      model: As for `match`.
      port: Port to listen on, at 127.0.0.1 only.
      settings: How to load the model.

    Raises:
      Error: If that does not work.
    """


# What follows is for LiteRT CLI. Runners do not need it.


@dataclasses.dataclass(frozen=True)
class Match:
  """A runner that knows a model."""

  name: str
  runner: Runner
  info: ModelInfo
  model: str | None = None


def check(info: ModelInfo, api: str, request: Mapping[str, Any]) -> None:
  """Raises ValueError if a request has fields that the model does not know."""
  known = sorted(info.apis[api])
  unknown = sorted(set(request) - {APIS[api], *known})
  if unknown:
    raise ValueError(
        f"This model does not know {', '.join(unknown)}. "
        + (f"It knows: {', '.join(known)}." if known else "It has no options.")
    )


def load(match: Match, model: str, settings: Settings) -> Engine:
  """Returns the engine for a model, and checks that it has its methods."""
  engine = match.runner.load(model, settings)
  if not isinstance(engine, Engine):
    raise TypeError(
        f"load() of the runner '{match.name}' has to return a subclass of"
        f" Engine, not a {type(engine).__name__}."
    )
  for api in match.info.apis:
    method = getattr(engine, api, None)
    stub = getattr(method, "__func__", method) is getattr(Engine, api)
    if stub or not callable(method):
      engine.close()
      raise TypeError(
          f"{type(engine).__name__} has no method {api}, but match() of the"
          f" runner '{match.name}' names it."
      )
  return engine


def ask(
    engine: Engine, api: str, request: Mapping[str, Any]
) -> Iterator[Mapping[str, Any]]:
  """Yields the answer of an engine, and checks its form."""
  answer = getattr(engine, api)(request)
  if not isinstance(answer, Iterator):
    raise TypeError(
        f"{api} has to yield its answer in pieces, not return a"
        f" {type(answer).__name__}."
    )
  try:
    for piece in answer:
      if not isinstance(piece, Mapping) or not set(piece) & set(_PIECES[api]):
        # Without the text of the model, which can be private.
        given = type(piece).__name__
        if isinstance(piece, Mapping):
          given += f" with {', '.join(map(str, piece)) or 'nothing'}"
        raise TypeError(
            f"{api} has to yield dicts with {' or '.join(_PIECES[api])}, not"
            f" a {given}."
        )
      yield piece
  finally:
    if hasattr(answer, "close"):  # Not all iterators have it.
      answer.close()


def _warn(message: str) -> None:
  click.secho(f"Warning: {message}", fg="yellow", err=True)


def _load_class(name: str, load) -> Runner | None:
  """Returns a runner, or None with a warning if it cannot be used."""
  try:
    runner = load()()
    if not isinstance(runner, Runner):
      raise TypeError("not a subclass of litert_cli.runners.Runner")
    if not runner.api_version:
      raise TypeError(f"its class needs `api_version = {API_VERSION}`")
    if runner.api_version != API_VERSION:
      raise TypeError(
          f"made for version {runner.api_version} of the interface, but this is"
          f" version {API_VERSION}. Update its package or LiteRT CLI"
      )
    return runner
  except Exception as e:  # pylint: disable=broad-exception-caught
    _warn(f"cannot use the runner '{name}': {type(e).__name__}: {e}")
    return None


def _builtin(path: str) -> type[Runner]:
  module, name = path.split(":")
  return getattr(importlib.import_module(module), name)


def find(model: str) -> Match | None:
  """Returns the runner for a model, or None.

  Runners of installed packages are asked first, by name, then those of LiteRT
  CLI. A broken one is left out with a warning.

  Args:
    model: What the user gave.
  """
  points = sorted(
      importlib.metadata.entry_points(group=ENTRY_POINT_GROUP),
      key=lambda p: (p.name, p.value),
  )
  loaders = [(p.name, p.load) for p in points]
  loaders += [(n, lambda p=p: _builtin(p)) for n, p in _BUILTIN.items()]
  for name, load in loaders:
    runner = _load_class(name, load)
    if runner is None:
      continue
    try:
      info = runner.match(model)
      if info is None:
        continue
      # Others are for a later LiteRT CLI.
      apis = {k: v for k, v in info.apis.items() if k in APIS}
      if not apis and not isinstance(runner, ServerRunner):
        raise ValueError(f"no known API among {list(info.apis)}")
      return Match(name, runner, dataclasses.replace(info, apis=apis))
    except Exception as e:  # pylint: disable=broad-exception-caught
      place = traceback.extract_tb(e.__traceback__)[-1]
      _warn(
          f"the runner '{name}' failed: {type(e).__name__}: {e}"
          f" ({place.filename}:{place.lineno})"
      )
  return None
