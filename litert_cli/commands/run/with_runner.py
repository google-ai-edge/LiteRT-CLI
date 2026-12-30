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

"""Runs the models of runners for `litert run`."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
import contextlib
import pathlib
import sys
from typing import Any

import click
from litert_cli import runners
from litert_cli.core import chat_api
from litert_cli.core import pieces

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
# For each API: what its models do, and an input for them.
_USE = {
    runners.CHAT_COMPLETIONS: 'chats. Give it a text: --prompt "..."',
    runners.AUDIO_TRANSCRIPTIONS: (
        "writes down speech. Give it a sound file: --input speech.wav"
    ),
    runners.AUDIO_SPEECH: 'speaks. Give it a text: --prompt "..."',
    runners.IMAGES_GENERATIONS: 'draws. Give it a text: --prompt "..."',
    runners.EMBEDDINGS: "embeds text. Serve it with: litert serve <model>",
}


def number(value: str) -> str | int | float:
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


def _request(
    info: runners.ModelInfo,
    files: Sequence[str],
    prompt: str | None,
) -> tuple[str, dict[str, Any]]:
  """Returns the API of the model that fits the input, and a request for it.

  A chat without a prompt has no messages yet.
  """
  if len(files) == 1 and prompt is None:
    if runners.AUDIO_TRANSCRIPTIONS in info.apis:
      try:
        sound = pathlib.Path(files[0]).expanduser().read_bytes()
      except OSError as e:
        raise click.ClickException(
            f"Cannot read {files[0]}: {e.strerror}"
        ) from e
      return runners.AUDIO_TRANSCRIPTIONS, {"file": sound}
  elif prompt and not files:
    for api in info.apis:
      if api == runners.CHAT_COMPLETIONS:
        return api, {"messages": [{"role": "user", "content": prompt}]}
      if api not in (runners.AUDIO_TRANSCRIPTIONS, runners.EMBEDDINGS):
        return api, {runners.APIS[api]: prompt}
  elif prompt is None and not files and sys.stdin.isatty():
    if runners.CHAT_COMPLETIONS in info.apis:
      return runners.CHAT_COMPLETIONS, {"messages": []}
  raise click.UsageError(f"This model {_USE[next(iter(info.apis))]}")


def _chat(
    answer: Iterator[Mapping[str, Any]], path: pathlib.Path | None = None
) -> str:
  """Prints an answer while it is made, or writes it to a file. Returns it."""
  text, finish = "", None
  for piece in answer:
    new = piece.get("content") or ""
    text += new
    finish = piece.get("finish_reason") or finish
    if not path:
      click.echo(new, nl=False)
  if path:
    path.write_text(text + "\n", encoding="utf-8")
  else:
    click.echo()
  if finish == "length":
    click.echo("The answer was cut off at the limit of tokens.", err=True)
  return text


def _talk(
    engine: runners.Engine, info: runners.ModelInfo, options: Mapping[str, Any]
) -> None:
  """Chats until the user ends it. All requests have the other `options`."""
  with contextlib.suppress(ImportError):
    import readline  # So that arrow keys work.  # pylint: disable=g-import-not-at-top,unused-import
  api = runners.CHAT_COMPLETIONS
  click.echo("Write a message. Ctrl-D ends the chat.", err=True)
  messages = []
  while True:
    # Only the answers go to a file that the user names with `>`.
    prompt = "> "
    if not sys.stdout.isatty():
      click.echo(prompt, nl=False, err=True)
      prompt = ""
    try:
      text = input(prompt)
    except (EOFError, KeyboardInterrupt):
      click.echo(err=True)
      return
    if not text.strip():
      continue
    said = [*messages, {"role": "user", "content": text}]
    try:
      request = chat_api.request({**options, "messages": said}, info.apis[api])
      runners.check(info, api, request)
      answer = _chat(runners.ask(engine, api, request))
    except ValueError as e:
      click.echo(f"Error: {e}", err=True)
      continue
    messages = [*said, {"role": "assistant", "content": answer}]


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
  if isinstance(match.runner, runners.ServerRunner):
    raise click.ClickException(
        f"{model} has a server of its own: litert serve {model}"
    )
  if set(match.info.apis) == {runners.EMBEDDINGS}:
    raise click.ClickException(
        f"{model} is an embedding model: litert serve {model}"
    )
  wrong = sorted(set(parameters) - _PARAMETERS)
  if wrong:
    raise click.UsageError(f"{', '.join(wrong)}: not for this model.")
  if len(accelerators) > 1:
    raise click.UsageError("Choose one accelerator for this model.")
  api, request = _request(match.info, files, prompt)
  given = {k: number(v) for k, v in options.items()}
  settings = runners.Settings(
      accelerator=accelerators[0] if accelerators else None,
      options={k: given.pop(k) for k in match.info.settings if k in given},
  )
  if runners.APIS[api] in given:
    raise click.UsageError(
        f"--model-params cannot set {runners.APIS[api]}. Use --prompt or"
        " --input."
    )
  path = pathlib.Path(output).expanduser() if output else None
  if path and not path.parent.is_dir():
    raise click.ClickException(f"No such folder: {path.parent}")
  try:
    talks = api == runners.CHAT_COMPLETIONS and not request["messages"]
    if talks and path:
      raise click.UsageError("--output needs a --prompt.")
    request |= given
    if talks:  # To check the options before the model is loaded.
      request["messages"] = [{"role": "user", "content": "Hi"}]
    if api == runners.CHAT_COMPLETIONS:
      request = chat_api.request(request, match.info.apis[api])
    runners.check(match.info, api, request)
    engine = runners.load(match, model, settings)
    try:
      if talks:
        _talk(engine, match.info, request)
        return
      answer = runners.ask(engine, api, request)
      if api == runners.CHAT_COMPLETIONS:
        _chat(answer, path)
        if not path:
          return
      elif api == runners.AUDIO_TRANSCRIPTIONS:
        text = pieces.text(answer)
        if not path:
          click.echo(text)
          return
        path.write_text(text + "\n", encoding="utf-8")
      elif api == runners.AUDIO_SPEECH:
        sound = pieces.wav(answer)
        path = path or _free_path("speech.wav")
        path.write_bytes(sound)
      elif api == runners.IMAGES_GENERATIONS:
        picture = pieces.png(answer)
        path = path or _free_path("image.png")
        path.write_bytes(picture)
      else:
        raise click.ClickException(
            f"{model} does not support `litert run` ({api}): litert serve"
            f" {model}"
        )
    finally:
      engine.close()
  except (ValueError, runners.Error) as e:
    raise click.ClickException(str(e)) from e
  click.echo(f"Wrote {path}")
