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

from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import filecmp
import functools
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import click
from litert_cli import runners
from litert_cli.commands import catalog as catalog_cmd
from litert_cli.commands import lm_device
from litert_cli.commands import lm_hf
from litert_cli.commands.run import with_runner
from litert_cli.core import catalog
from litert_cli.core import constants
from litert_cli.core import deps
from litert_cli.core import media_server
from litert_cli.core import runner_process
from litert_cli.core import server_process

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


def _ram_gb() -> float | None:
  ram = lm_hf.physical_ram_bytes()
  return ram / (1024**3) if ram else None


def general_files(
    files: Sequence[str], sizes: Mapping[str, int] | None = None
) -> list[str]:
  """Returns the .litertlm files of a repo that a computer may run.

  Delegates to `core.catalog.general_files` with this machine's physical RAM.
  """
  return catalog.general_files(files, sizes, ram_gb=_ram_gb())


def _import_repo(repo_id: str, *, targets: Collection[str] = ()) -> str:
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
  selection = catalog_cmd.load_catalog().select_file(
      repo_id,
      files,
      sizes=repo.litertlm_sizes,
      targets=targets,
      ram_gb=_ram_gb(),
  )
  if selection.file is None:
    raise click.ClickException(
        f"{repo_id} only has .litertlm files that cannot be picked"
        f" automatically ({selection.reason}). Import one and use its name:\n"
        + "\n".join(
            f"  litert lm import --from-huggingface-repo {repo_id} {f} NAME"
            for f in selection.candidates or files
        )
    )
  if len(files) > 1:
    click.echo(
        f"Using {selection.file} ({selection.reason}). To choose another:"
        f" litert lm import --from-huggingface-repo {repo_id} FILE NAME, then"
        " use NAME"
    )
  _import(["--from-huggingface-repo", repo_id, "--", selection.file, repo_id])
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


def _start_chat_server(
    args: Sequence[str], port: int
) -> subprocess.Popen[bytes]:
  """Starts litert-lm and waits until it listens."""
  process = subprocess.Popen([litert_lm(), *args])
  try:
    while process.poll() is None:
      try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return process
      except OSError:
        time.sleep(0.1)
  except BaseException:  # Also if this program is stopped here.
    runner_process.end(process)
    raise
  raise click.ClickException(
      f"`litert-lm serve` ended with exit code {process.returncode}."
  )


def _settings_for(
    match: runners.Match, settings: runners.Settings
) -> runners.Settings:
  """Returns the settings without the options of other models."""
  options = {
      k: v for k, v in settings.options.items() if k in match.info.settings
  }
  return dataclasses.replace(settings, options=options)


def _serve_media(
    host: str,
    port: int,
    media: dict[str, runners.Match],
    settings: runners.Settings,
    chat_args: Callable[[int], Sequence[str]] | None,
    api_key: str | None = None,
) -> None:
  """Serves speech and image models, with the chat server behind.

  Args:
    host: Address to listen on.
    port: Port to listen on.
    media: Runners of the models by name.
    settings: How to load the models of runners.
    chat_args: Gives the arguments for litert-lm with a port, if there are chat
      models.
  """
  processes, models, servers = {}, {}, {}
  for name, match in media.items():
    own = _settings_for(match, settings)
    if isinstance(match.runner, runners.ServerRunner):
      servers[name] = processes[name] = server_process.ServerProcess(
          name, match.runner, own
      )
    else:
      processes[name] = runner_process.Process(match.model or name, own)
      models[name] = media_server.Media(match.info, processes[name])
  chat = None
  # So that the processes end as well when this one is stopped.
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
  try:
    kwargs = {"api_key": api_key} if api_key else {}
    with media_server.Server(
        host, port, models, None, servers, **kwargs
    ) as server:
      for name, process in processes.items():
        click.echo(f"Loading {name}")
        process.start()
      if chat_args:
        # Not earlier: others could take the port while models are loaded.
        server.chat_port = server_process.free_port()
        chat = _start_chat_server(chat_args(server.chat_port), server.chat_port)
        # Without this server there is none, as if it ran alone.
        threading.Thread(
            target=lambda: (chat.wait(), server.shutdown()), daemon=True
        ).start()
      click.echo("Ready")
      server.serve_forever()
      sys.exit(chat.returncode if chat else 0)
  except runners.Error as e:
    raise click.ClickException(str(e)) from e
  except KeyboardInterrupt:
    sys.exit(130)
  finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # Do not stop half way.
    for process in processes.values():
      process.close()
    if chat:
      runner_process.end(chat)


def _load_options(
    given: Sequence[str], media: Mapping[str, runners.Match]
) -> dict[str, str | int | float]:
  """Returns the settings that the user gave for loading models."""
  known = sorted({o for m in media.values() for o in m.info.settings})
  options = {}
  for text in given:
    key, separator, value = text.partition("=")
    if not separator or key not in known:
      raise click.UsageError(
          f"--model-params {text}: "
          + (
              f"use KEY=VALUE with {', '.join(known)}."
              if known
              else "no model here has settings."
          )
      )
    options[key] = with_runner.number(value)
  return options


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


def resolve_catalog_ref(reference: str) -> str:
  """Resolves a catalog id or alias to its Hugging Face repo id."""
  if (
      lm_hf.is_imported(reference)
      or lm_hf.looks_like_hf_repo(reference)
      or reference.endswith(".litertlm")
      or os.path.exists(os.path.expanduser(reference))
  ):
    return reference
  entry = catalog_cmd.load_catalog().get(reference)
  if entry is None:
    return reference
  click.echo(f"Using catalog model '{entry.id}' ({entry.repo}).", err=True)
  return entry.repo


def prepare_model(reference: str, *, targets: Collection[str] = ()) -> str:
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
  reference = resolve_catalog_ref(reference)
  if lm_hf.is_imported(reference):
    return reference
  if lm_hf.looks_like_hf_repo(reference):
    return _import_repo(reference, targets=targets)
  raise click.ClickException(
      f"No model '{reference}'. Give a catalog id (`litert catalog models`),"
      " the name of a model in `litert lm list`, a .litertlm file, or a Hugging"
      " Face repo id (org/name)."
  )


def _resolve_models(
    models: Sequence[str], served_model_name: Sequence[str]
) -> tuple[dict[str, runners.Match], list[str]]:
  """Splits `models` into aliased runner matches and chat models."""
  if any(not n.strip() for n in served_model_name):
    raise click.UsageError("--served-model-name must not be empty.")
  matched_runners: list[tuple[str, runners.Match]] = []
  chat_models: list[str] = []
  for raw in models:
    if match := runners.find(raw):
      matched_runners.append((raw, match))
      continue
    resolved = resolve_catalog_ref(raw)
    if resolved != raw and (match := runners.find(resolved)):
      matched_runners.append((resolved, match))
    else:
      chat_models.append(resolved)

  if served_model_name:
    if not matched_runners:
      raise click.UsageError(
          "--served-model-name is supported for runner models only; for"
          " .litertlm files use `litert lm import FILE NAME`."
      )
    if len(served_model_name) != len(matched_runners):
      raise click.UsageError(
          "--served-model-name must be given once per runner MODEL"
          f" (got {len(served_model_name)} for {len(matched_runners)})."
      )

  media: dict[str, runners.Match] = {}
  for idx, (target, match) in enumerate(matched_runners):
    override = served_model_name[idx].strip() if served_model_name else None
    served_name = override or match.info.served_name or target
    if served_name != target and isinstance(match.runner, runners.ServerRunner):
      raise click.UsageError(
          f"Cannot alias ServerRunner model '{target}' as '{served_name}';"
          " server runners require requests to use their original model name."
      )
    if served_name in media:
      raise click.UsageError(
          f"{served_name} is the name of two models. Give the file another"
          " name."
      )
    media[served_name] = (
        dataclasses.replace(match, model=target)
        if served_name != target
        else match
    )
  return media, chat_models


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
    "--model-params",
    multiple=True,
    metavar="KEY=VALUE",
    help="Setting for loading the models of runners (experimental).",
)
@click.option(
    "--accelerator",
    type=click.Choice(["cpu", "gpu", "npu"]),
    help=(
        "Where to run the models. By default the GPU on a Mac with Apple"
        " silicon; elsewhere LiteRT-LM decides."
    ),
)
@click.option(
    "--api-key",
    envvar="LITERT_API_KEY",
    default=None,
    help=(
        "Require this key via Authorization: Bearer or X-API-Key (also reads"
        " $LITERT_API_KEY)."
    ),
)
@click.option(
    "--served-model-name",
    multiple=True,
    metavar="NAME",
    help=(
        "Model name to expose in the OpenAI API for each runner MODEL (in"
        " order)."
    ),
)
def serve_cmd(
    models: tuple[str, ...],
    host: str,
    port: int,
    context_window: int | None,
    accelerator: str | None,
    model_params: tuple[str, ...],
    api_key: str | None,
    served_model_name: tuple[str, ...],
) -> None:
  """Serves models with an OpenAI-compatible API.

  MODEL is the name of a model in `litert lm list`, a .litertlm file, or a
  Hugging Face repo id with a .litertlm file, which is downloaded once. Without
  MODEL, the imported models are served.

  This prepares the models and then runs `litert-lm serve`. One request is
  answered at a time; others wait. A model is loaded by its first request.

  Models that a runner knows, such as speech and image models, can be served as
  well, alone or with others (experimental). Each has a process of its own.

  Examples:

    $ litert serve litert-community/gemma-4-E2B-it-litert-lm

    $ litert serve ./my_model.litertlm --context-window 32768

    $ litert serve litert-community/whisper-tiny litert-community/Kokoro-82M
  """
  _check_address(host, port)
  media, chat_models = _resolve_models(models, served_model_name)
  options = _load_options(model_params, media)
  has_chat = bool(chat_models) or not media
  if has_chat:
    deps.ensure_extra("lm")
  targets = (accelerator,) if accelerator else ()
  names = [prepare_model(m, targets=targets) for m in chat_models]
  if both := sorted(set(names) & set(media)):
    raise click.UsageError(
        f"{both[0]} is the name of two models. Give the file another name."
    )
  lm_device.warn_if_missing(accelerator)
  on_gpu = []
  if has_chat and not accelerator:
    on_gpu = lm_device.choose(names or _imported_models())
  api_key = api_key.strip() if api_key else None
  if host not in _LOOPBACK and not api_key:
    click.secho(
        f"Warning: everyone who can reach {host}:{port} can use the models.",
        fg="yellow",
        err=True,
    )
  address = f"[{host}]" if ":" in host else host
  url = f"http://{address}:{port}"
  if names or media:
    click.echo(f"Models: {', '.join([*names, *media])}")
  click.echo(f"API: {url}/v1")
  chats = [
      *names,
      *(m for m in media if runners.CHAT_COMPLETIONS in media[m].info.apis),
  ]
  if not has_chat and not chats:
    pass
  elif context_window:
    connect = "litert connect opencode --output opencode.json"
    if chats:
      connect += f" --model {chats[0]}"
    connect += f" --context-window {context_window}"
    if port != 9379 or host not in ("127.0.0.1", "localhost"):
      connect += f" --base-url {url}"
    if api_key:
      connect += ' --api-key "$LITERT_API_KEY"'
    click.echo(f"Coding agent: {connect}")
  else:
    click.echo(
        "For a coding agent, start this with --context-window 32768: the"
        " default is often too short for its first message."
    )
  sys.stdout.flush()

  def chat_args(chat_host: str, chat_port: int) -> list[str]:
    command = ["serve", "--host", chat_host, "--port", str(chat_port)]
    values = {"max_num_tokens": context_window, "backend": accelerator}
    values = {k: v for k, v in values.items() if v}
    if values or on_gpu:
      # By the public port, so that every start writes the same file.
      command += ["--config", _write_config(names, values, port, on_gpu)]
    return command

  if media or api_key:  # Then the chat server sits behind media_server.
    chat = functools.partial(chat_args, "127.0.0.1") if has_chat else None
    settings = runners.Settings(accelerator, context_window, options)
    kwargs = {"api_key": api_key} if api_key else {}
    _serve_media(host, port, media, settings, chat, **kwargs)
  else:
    run_litert_lm(chat_args(host, port))
