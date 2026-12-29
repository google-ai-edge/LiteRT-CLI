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

"""Command to serve language models with an OpenAI-compatible API."""

from __future__ import annotations

from collections.abc import Sequence
import filecmp
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
from typing import Any

import click
from litert_cli.commands import lm_device
from litert_cli.commands import lm_hf
from litert_cli.core import constants
from litert_cli.core import deps

# In the names of .litertlm files that only run on certain chips or in browsers.
_SPECIAL_BUILD = re.compile(
    r"google_tensor|qualcomm|mediatek|intel|coreai|npu|[-_.](web|(sm|qcs|mt)\d{4})",
    re.IGNORECASE,
)
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def litert_lm() -> str:
  """Returns the path of the litert-lm program."""
  # Next to this Python first: the virtual environment may not be active.
  folder = pathlib.Path(sys.executable or "").parent
  program = shutil.which("litert-lm", path=str(folder)) or shutil.which(
      "litert-lm"
  )
  if not program:
    raise click.ClickException(
        "'litert-lm' executable not found. Install it with `pip install"
        " litert-lm-nightly`."
    )
  return program


def _import(args: Sequence[str]) -> None:
  deps.ensure_extra("lm")
  if subprocess.run([litert_lm(), "import", *args], check=False).returncode:
    raise click.ClickException(f"Could not import {args[-1]}.")


def general_files(files: Sequence[str]) -> list[str]:
  """Returns the .litertlm files of a repo that a computer may run.

  Leaves out builds for certain chips and for browsers, if others are there.
  Of `model.litertlm` and variants of it such as `model-gpu.litertlm`, only the
  first is left.

  Args:
    files: The .litertlm files of a repo.
  """
  general = [f for f in files if not _SPECIAL_BUILD.search(f)] or list(files)
  if not general:
    return []
  shortest = min(general, key=len)
  stem = shortest.removesuffix(".litertlm")
  return [shortest] if all(f.startswith(stem) for f in general) else general


def _import_repo(repo_id: str) -> str:
  """Imports the .litertlm file of a Hugging Face repo."""
  try:
    repo = lm_hf.inspect_repo(repo_id)
  except lm_hf.HubUnreachableError as e:
    raise click.ClickException(
        f"Could not reach the Hugging Face Hub to look up '{repo_id}' ({e})."
    ) from e
  files = repo.litertlm_files
  if not files:
    message = f"{repo_id} has no .litertlm file."
    if repo.has_config:
      message += (
          " Look for a converted version on"
          " https://huggingface.co/litert-community, or convert it first with"
          f" `litert convert {repo_id}` (see `litert convert --help`)."
      )
    raise click.ClickException(message)
  general = general_files(files)
  if len(general) > 1:
    raise click.ClickException(
        f"{repo_id} has {len(general)} .litertlm files that may fit. Import"
        " one of them and use its name:\n"
        + "\n".join(
            f"  litert lm import --from-huggingface-repo {repo_id} {f} NAME"
            for f in general
        )
    )
  if len(files) > 1:
    click.echo(
        f"Using {general[0]}, the general one of {len(files)} .litertlm files."
        " To choose another: litert lm import --from-huggingface-repo"
        f" {repo_id} FILE NAME, then use NAME"
    )
  _import(["--from-huggingface-repo", repo_id, "--", general[0], repo_id])
  return repo_id


def _write_config(
    names: Sequence[str],
    values: dict[str, Any],
    port: int,
    on_gpu: Sequence[str] = (),
) -> str:
  """Writes a config file for litert-lm and returns its path.

  Args:
    names: The models that the values are for. Empty for all.
    values: Settings that override those in the user's config file, which stays
      as it is.
    port: Port of the server. Each one has a file of its own.
    on_gpu: Models that run on the GPU.
  """
  user_config = lm_device.config_file()
  config = {}
  if user_config.is_file():
    try:
      text = user_config.read_text(encoding="utf-8").strip()
      config = json.loads(text or "{}")
    except ValueError as e:
      raise click.ClickException(f"Cannot read {user_config}: {e}") from e
  if not isinstance(config, dict):
    raise click.ClickException(f"Cannot read {user_config}: not a JSON object")
  models = config["models"] = dict(config.get("models") or {})

  def update(name: str, new: dict[str, Any]) -> None:
    other = lm_device.other_name(name)
    key = other if name not in models and other in models else name
    models[key] = {**(models.get(key) or {}), **new}

  for name in names:
    update(name, values)
  if not names:
    config["default"] = {**(config.get("default") or {}), **values}
    for name, model in models.items():
      models[name] = {**(model or {}), **values}
  for name in on_gpu:
    update(name, {"backend": "gpu"})
  path = pathlib.Path(constants.LITERT_CLI_CACHE_DIR) / f"serve-{port}.json"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(config, indent=2), encoding="utf-8")
  return str(path)


def _imported_models() -> list[str]:
  folder = pathlib.Path(lm_hf.imported_path("x")).parents[1]
  return sorted(p.parent.name for p in folder.glob("*/model.litertlm"))


def _check_address(host: str, port: int) -> None:
  """Fails if the server could not listen there."""
  try:
    # The server uses IPv6 only for an address with a colon.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    _, kind, protocol, _, address = socket.getaddrinfo(
        host, port, family=family, type=socket.SOCK_STREAM
    )[0]
    with socket.socket(family, kind, protocol) as s:
      if os.name != "nt":  # There it would allow a port that is in use.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      s.bind(address)
  except OSError as e:
    raise click.ClickException(
        f"Cannot listen on {host}:{port} ({e.strerror}). If another server"
        " runs there, stop it or choose another port with --port."
    ) from e


def run_litert_lm(args: Sequence[str]) -> None:
  """Runs litert-lm in place of this program."""
  command = [litert_lm(), *args]
  if os.name != "nt":
    # Takes the place of this process, so whoever stops it stops litert-lm.
    os.execv(command[0], command)
  try:
    sys.exit(subprocess.run(command, check=False).returncode)
  except KeyboardInterrupt:  # litert-lm got it as well and has ended.
    sys.exit(130)


def prepare_model(reference: str) -> str:
  """Makes a model available to litert-lm and returns its name there.

  Args:
    reference: The name of an imported model, a .litertlm file, or a Hugging
      Face repo id (org/name).

  Returns:
    The name to use in requests.

  Raises:
    click.ClickException: If there is no such model.
  """
  if lm_hf.is_imported(reference):
    return reference
  path = pathlib.Path(reference).expanduser()
  if reference.endswith(".litertlm"):
    if not path.is_file():
      raise click.ClickException(f"Model file not found: {reference}")
    # The folder says more than the file name `model.litertlm`.
    name = path.stem if path.stem != "model" else path.resolve().parent.name
    if lm_hf.is_imported(name):
      imported = lm_hf.imported_path(name)
      # A copy if the two are on different disks.
      if os.path.samefile(path, imported) or filecmp.cmp(
          path, imported, shallow=False
      ):
        return name
      raise click.ClickException(
          f"Another model is imported as '{name}'. Import {reference} with a"
          f" different name: litert lm import {reference} NAME"
      )
    # A hard link where possible, which takes no space.
    _import(["--", str(path), name])
    return name
  if lm_hf.looks_like_hf_repo(reference):
    return _import_repo(reference)
  raise click.ClickException(
      f"No model '{reference}'. Give the name of a model in `litert lm list`, a"
      " .litertlm file, or a Hugging Face repo id (org/name)."
  )


@click.command("serve")
@click.argument("models", nargs=-1, metavar="[MODEL]...")
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help=(
        "Address to listen on. Others can use the server if it is not a local"
        " one: it checks no key."
    ),
)
@click.option(
    "--port", default=9379, show_default=True, type=click.IntRange(1, 65535)
)
@click.option(
    "--context-window",
    type=click.IntRange(min=1),
    help=(
        "Longest conversation in tokens. Coding agents need 16384 or more. By"
        " default LiteRT-LM decides."
    ),
)
@click.option(
    "--accelerator",
    type=click.Choice(["cpu", "gpu", "npu"]),
    help=(
        "Where to run the models. By default the GPU on a Mac with Apple"
        " silicon; elsewhere LiteRT-LM decides."
    ),
)
@deps.require_extra("lm")
def serve_cmd(
    models: tuple[str, ...],
    host: str,
    port: int,
    context_window: int | None,
    accelerator: str | None,
) -> None:
  """Serves language models with an OpenAI-compatible API.

  MODEL is the name of a model in `litert lm list`, a .litertlm file, or a
  Hugging Face repo id with a .litertlm file, which is downloaded once. Without
  MODEL, the imported models are served.

  This prepares the models and then runs `litert-lm serve`. One request is
  answered at a time; others wait. A model is loaded by its first request.

  Examples:

    $ litert serve litert-community/gemma-4-E2B-it-litert-lm

    $ litert serve ./my_model.litertlm --context-window 32768
  """
  _check_address(host, port)
  names = [prepare_model(m) for m in models]
  lm_device.warn_if_missing(accelerator)
  on_gpu = [] if accelerator else lm_device.choose(names or _imported_models())
  if host not in _LOOPBACK:
    click.secho(
        f"Warning: everyone who can reach {host}:{port} can use the models.",
        fg="yellow",
        err=True,
    )
  address = f"[{host}]" if ":" in host else host
  url = f"http://{address}:{port}"
  if names:
    click.echo(f"Models: {', '.join(names)}")
  click.echo(f"API: {url}/v1")
  if context_window:
    connect = "litert connect opencode --output opencode.json"
    if names:
      connect += f" --model {names[0]}"
    connect += f" --context-window {context_window}"
    if port != 9379 or host not in ("127.0.0.1", "localhost"):
      connect += f" --base-url {url}"
    click.echo(f"Coding agent: {connect}")
  else:
    click.echo(
        "For a coding agent, start this with --context-window 32768: the"
        " default is often too short for its first message."
    )
  sys.stdout.flush()
  command = ["serve", "--host", host, "--port", str(port)]
  values = {"max_num_tokens": context_window, "backend": accelerator}
  values = {k: v for k, v in values.items() if v}
  if values or on_gpu:
    command += ["--config", _write_config(names, values, port, on_gpu)]
  run_litert_lm(command)
