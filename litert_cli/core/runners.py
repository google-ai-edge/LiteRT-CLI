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

"""Runners: how `litert` runs models that are neither .tflite nor chat models.

This interface is experimental and may change.

A runner says which models it knows and loads them. LiteRT CLI does the rest:
options, files, and the API of `litert serve`. A package adds a runner with an
entry point:

  [project.entry-points."litert_cli.runners"]
  my-runner = "my_package:MyRunner"   # a subclass of Runner

After `pip install my-package`, `litert run` and `litert serve` use it. No code
of LiteRT CLI has to change.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
import importlib
import importlib.metadata

import click

ENTRY_POINT_GROUP = "litert_cli.runners"

TRANSCRIPTION = "transcription"  # Speech to text.
SPEECH = "speech"  # Text to speech.
IMAGE = "image"  # Text to a picture.
TASKS = (TRANSCRIPTION, SPEECH, IMAGE)

# Runners of LiteRT CLI itself, as "module:class" by name.
_BUILTIN = {"omni": "litert_cli.core.omni:OmniRunner"}


@dataclasses.dataclass(frozen=True)
class Inputs:
  """What a model gets.

  Attributes:
    text: What to say or to draw.
    audio: A sound file: WAV, and what else the runner can read.
    options: More settings by name, such as `voice`, `language`, `width`,
      `height`, `steps` and `seed`. A runner reports those it does not know.
  """

  text: str | None = None
  audio: bytes | None = None
  options: Mapping[str, str | int | float] = dataclasses.field(
      default_factory=dict
  )


@dataclasses.dataclass(frozen=True)
class Outputs:
  """What a model answers: the field that belongs to its task."""

  text: str | None = None
  audio: bytes | None = None  # A WAV file.
  image: bytes | None = None  # A PNG file.


class Error(Exception):
  """A model could not be loaded or has failed. The user sees the message."""


class Model(abc.ABC):
  """A loaded model. It gets one request at a time."""

  @abc.abstractmethod
  def run(self, inputs: Inputs) -> Outputs:
    """Answers one request.

    Args:
      inputs: The request.

    Raises:
      ValueError: If the request is wrong. The model can be used again.
      Error: If the model has failed. It is closed then, and `litert serve`
      loads
        it again for the next request.
    """

  def close(self) -> None:
    """Frees what the model holds."""


class Runner(abc.ABC):
  """Knows and loads some models. Made without arguments."""

  @abc.abstractmethod
  def match(self, model: str) -> str | None:
    """Returns the task of a model, or None if this runner does not know it.

    This is asked for every model, so it must be fast and must not download
    anything or import large packages.

    Args:
      model: What the user gave: a Hugging Face repo id, a path or a name.
    """

  @abc.abstractmethod
  def load(self, model: str, accelerator: str | None = None) -> Model:
    """Loads a model for which `match` gave a task. May download it first.

    Args:
      model: As for `match`.
      accelerator: "cpu", "gpu" or "npu", or None if the runner should choose.

    Raises:
      Error: If that does not work.
    """


@dataclasses.dataclass(frozen=True)
class Match:
  """A runner that knows a model."""

  name: str
  task: str
  runner: Runner


def _load_class(name: str, load) -> Runner | None:
  """Returns a runner, or None with a warning if its package is broken."""
  try:
    runner = load()()
    if not isinstance(runner, Runner):
      raise TypeError("not a subclass of litert_cli.core.runners.Runner")
    return runner
  except Exception as e:  # pylint: disable=broad-exception-caught
    click.secho(
        f"Warning: cannot use the runner '{name}': {type(e).__name__}: {e}",
        fg="yellow",
        err=True,
    )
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
      task = runner.match(model)
      if task is not None and task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    except Exception as e:  # pylint: disable=broad-exception-caught
      click.secho(
          f"Warning: the runner '{name}' failed: {type(e).__name__}: {e}",
          fg="yellow",
          err=True,
      )
      continue
    if task is not None:
      return Match(name, task, runner)
  return None
