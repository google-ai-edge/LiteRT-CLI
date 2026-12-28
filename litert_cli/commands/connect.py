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

"""Command to point a coding agent at a local model server."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any
import urllib.parse

import click
import requests

# Where `litert serve` listens.
_DEFAULT_BASE_URL = "http://127.0.0.1:9379"
_TIMEOUT_SECS = 5
_EFFORTS = ("none", "minimal", "low", "medium", "high")


def _api_root(base_url: str) -> str:
  """Returns the address of the API, which ends in /v1."""
  root = base_url.strip().rstrip("/")
  parsed = urllib.parse.urlparse(root)
  if parsed.scheme not in ("http", "https") or not parsed.netloc:
    raise click.BadParameter(
        f"'{base_url}' is not an http or https address.",
        param_hint="'--base-url'",
    )
  return root if root.endswith("/v1") else f"{root}/v1"


def _only_model(root: str, api_key: str) -> str:
  """Returns the model of a server that has a single one."""
  try:
    response = requests.get(
        f"{root}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=_TIMEOUT_SECS,
    )
    response.raise_for_status()
    ids = [str(m["id"]) for m in response.json()["data"]]
  except (requests.RequestException, ValueError, KeyError, TypeError) as e:
    raise click.ClickException(
        f"Could not ask {root} for its models ({type(e).__name__}). Start a"
        " server with `litert serve`, or name the model with --model."
    ) from e
  if not ids:
    raise click.ClickException(
        f"{root} has no models. Import one with `litert lm import`."
    )
  if len(ids) > 1:
    raise click.ClickException(
        f"{root} has {len(ids)} models. Choose one with --model:\n"
        + "\n".join(f"  - {i}" for i in ids)
    )
  return ids[0]


def opencode_config(
    root: str,
    model: str,
    *,
    small_model: str | None = None,
    reasoning_effort: str | None = None,
    context_window: int = 32768,
    api_key: str = "litert-local",
) -> dict[str, Any]:
  """Returns the content of opencode.json.

  Args:
    root: Address of the API.
    model: The model that does the work.
    small_model: Model for side jobs such as session titles. Without one, a
      title makes the agent wait for the main model.
    reasoning_effort: How long the models think.
    context_window: Tokens of a conversation before the agent shortens it.
    api_key: Key to send.
  """
  entry = {
      "limit": {
          "context": context_window,
          "output": min(8192, context_window // 4),
      }
  }
  if reasoning_effort:
    entry["options"] = {"reasoningEffort": reasoning_effort}
  models = [model, small_model] if small_model else [model]
  config = {
      "$schema": "https://opencode.ai/config.json",
      "provider": {
          "litert": {
              "npm": "@ai-sdk/openai-compatible",
              "name": "LiteRT (local)",
              "options": {"baseURL": root, "apiKey": api_key},
              "models": {m: {"name": m, **entry} for m in models},
          }
      },
      "model": f"litert/{model}",
  }
  if small_model:
    config["small_model"] = f"litert/{small_model}"
  return config


def pi_config(
    root: str,
    model: str,
    *,
    context_window: int = 32768,
    api_key: str = "litert-local",
) -> dict[str, Any]:
  """Returns the content of ~/.pi/agent/models.json."""
  return {
      "providers": {
          "litert": {
              "baseUrl": root,
              "apiKey": api_key,
              "api": "openai-completions",
              "models": [{
                  "id": model,
                  "name": f"{model} (LiteRT)",
                  "reasoning": True,
                  "input": ["text"],
                  "contextWindow": context_window,
                  "maxTokens": min(8192, context_window // 4),
              }],
          }
      }
  }


def _write(path: pathlib.Path, text: str, force: bool) -> None:
  """Writes a file that only the user can read, as it can hold a key."""
  path.parent.mkdir(parents=True, exist_ok=True)
  if force:
    path.unlink(missing_ok=True)
  try:
    # O_EXCL: neither replaces a file nor follows a link.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
  except FileExistsError as e:
    raise click.ClickException(
        f"{path} exists. Run without --output to see the configuration and add"
        " it by hand, or pass --force to replace the file."
    ) from e
  with os.fdopen(fd, "w", encoding="utf-8") as f:
    f.write(text)


@click.command("connect")
@click.argument("agent", type=click.Choice(["opencode", "pi"]))
@click.option(
    "--model",
    help="Model to use. By default the one of the server, if it has only one.",
)
@click.option(
    "--base-url",
    default=_DEFAULT_BASE_URL,
    show_default=True,
    help="Address of an OpenAI-compatible server.",
)
@click.option(
    "--small-model",
    help="Fast model for side jobs such as session titles (opencode).",
)
@click.option(
    "--reasoning-effort",
    type=click.Choice(_EFFORTS),
    help="How long the model thinks, if the server supports it (opencode).",
)
@click.option(
    "--context-window",
    type=click.IntRange(min=1024),
    default=32768,
    show_default=True,
    help="Tokens of a conversation before the agent shortens it.",
)
@click.option(
    "--api-key",
    default="litert-local",
    show_default=True,
    help="Key to send. `litert serve` does not check it.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=pathlib.Path),
    help="File to write. By default the configuration is only printed.",
)
@click.option("--force", is_flag=True, help="Replace the file of --output.")
def connect_cmd(
    agent: str,
    model: str | None,
    base_url: str,
    small_model: str | None,
    reasoning_effort: str | None,
    context_window: int,
    api_key: str,
    output: pathlib.Path | None,
    force: bool,
) -> None:
  """Prints the configuration that lets a coding agent use a local model.

  Examples:

    $ litert serve

    $ litert connect opencode --output opencode.json && opencode

    $ litert connect pi --output ~/.pi/agent/models.json
  """
  if agent != "opencode" and (small_model or reasoning_effort):
    raise click.UsageError(
        "--small-model and --reasoning-effort only work with opencode."
    )
  root = _api_root(base_url)
  model = model or _only_model(root, api_key)
  if agent == "opencode":
    config = opencode_config(
        root,
        model,
        small_model=small_model,
        reasoning_effort=reasoning_effort,
        context_window=context_window,
        api_key=api_key,
    )
    path, start = "opencode.json", "opencode"
  else:
    config = pi_config(
        root, model, context_window=context_window, api_key=api_key
    )
    path = "~/.pi/agent/models.json"
    start = f"pi --provider litert --model {model}"
  text = json.dumps(config, indent=2) + "\n"
  note = (
      f"The server must allow {context_window} tokens (litert serve"
      f" --context-window {context_window}). Else the agent can repeat its"
      " first message forever."
  )
  if output is None:
    click.echo(text, nl=False)
    click.echo(f"Save this as {path}, then run: {start}\n{note}", err=True)
    return
  _write(output.expanduser(), text, force)
  click.echo(f"Wrote {output}. Now run: {start}\n{note}")
