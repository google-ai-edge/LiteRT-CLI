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

"""Runs speech and image models for `litert run`."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import pathlib

import click
from litert_cli.core import runners

_PARAMETERS = frozenset((
    "model",
    "--input",
    "--prompt",
    "--output",
    "--model-params",
    "--accelerator",
    "--cpu",
    "--gpu",
    "--npu",
))
# For each task that writes a file: its name and what is in it.
_FILES = {runners.SPEECH: "speech.wav", runners.IMAGE: "image.png"}


def _number(value: str) -> str | int | float:
  for kind in (int, float):
    try:
      return kind(value)
    except ValueError:
      pass
  return value


def _free_path(name: str) -> pathlib.Path:
  """Returns name, or name-2 and so on if there is such a file."""
  path = first = pathlib.Path(name)
  number = 1
  while path.exists():
    number += 1
    path = first.with_stem(f"{first.stem}-{number}")
  return path


def _inputs(
    task: str,
    files: Sequence[str],
    prompt: str | None,
    options: Mapping[str, str],
) -> runners.Inputs:
  """Returns the request, after checking that it fits the task."""
  numbers = {k: _number(v) for k, v in options.items()}
  if task == runners.TRANSCRIPTION:
    if len(files) != 1 or prompt is not None:
      raise click.UsageError(
          "This model writes down speech. Give it a sound file:"
          " --input speech.wav"
      )
    try:
      audio = pathlib.Path(files[0]).expanduser().read_bytes()
    except OSError as e:
      raise click.ClickException(f"Cannot read {files[0]}: {e.strerror}") from e
    return runners.Inputs(audio=audio, options=numbers)
  if files or not prompt:
    what = "speaks" if task == runners.SPEECH else "draws"
    raise click.UsageError(f'This model {what}. Give it a text: --prompt "..."')
  return runners.Inputs(text=prompt, options=numbers)


def run(
    match: runners.Match,
    model: str,
    files: Sequence[str],
    prompt: str | None,
    output: str | None,
    accelerators: Sequence[str],
    options: Mapping[str, str],
    parameters: Collection[str],
) -> None:
  """Runs a model once and prints or writes its answer.

  Args:
    match: Result of `runners.find`.
    model: What the user gave to `litert run`.
    files: Values of --input.
    prompt: Value of --prompt.
    output: Value of --output.
    accelerators: Those that the user chose, if any.
    options: Values of --model-params.
    parameters: Those of `litert run` that the user gave, such as "--gpu".

  Raises:
    click.ClickException: If the request is wrong or the model fails.
  """
  wrong = sorted(set(parameters) - _PARAMETERS)
  if wrong:
    raise click.UsageError(f"{', '.join(wrong)}: not for this model.")
  if len(accelerators) > 1:
    raise click.UsageError("Choose one accelerator for this model.")
  inputs = _inputs(match.task, files, prompt, options)
  path = pathlib.Path(output).expanduser() if output else None
  if path and not path.parent.is_dir():
    raise click.ClickException(f"No such folder: {path.parent}")
  try:
    loaded = match.runner.load(model, accelerators[0] if accelerators else None)
    try:
      answer = loaded.run(inputs)
    finally:
      loaded.close()
  except (ValueError, runners.Error) as e:
    raise click.ClickException(str(e)) from e

  data = {
      runners.TRANSCRIPTION: answer.text,
      runners.SPEECH: answer.audio,
      runners.IMAGE: answer.image,
  }[match.task]
  if data is None:
    raise click.ClickException(f"The runner '{match.name}' gave no answer.")
  if match.task == runners.TRANSCRIPTION:
    if not path:
      click.echo(data)
      return
    path.write_text(data + "\n", encoding="utf-8")
  else:
    path = path or _free_path(_FILES[match.task])
    path.write_bytes(data)
  click.echo(f"Wrote {path}")
