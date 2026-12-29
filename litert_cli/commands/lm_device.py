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

"""Chooses where language models run if the user does not say so."""

from __future__ import annotations

from collections.abc import Sequence
import glob
import importlib
import io
import json
import os
import pathlib
import platform
import sys
from typing import Any

import click
from litert_cli.commands import lm_hf

# A GPU that programs can use on Linux: any, NVIDIA, WSL.
_LINUX_GPUS = ("/dev/dri/renderD*", "/dev/nvidia[0-9]*", "/dev/dxg")


def config_file() -> pathlib.Path:
  """Returns the path of the user's config file for LiteRT-LM."""
  return pathlib.Path(lm_hf.imported_path("x")).parents[2] / "config.json"


def other_name(name: str) -> str:
  """Returns the other of org/name and org--name, which are the same model."""
  pair = ("/", "--") if "/" in name else ("--", "/")
  return name.replace(*pair)


def _name_of_file(path: str) -> str:
  """Returns the name of a model file in the config file of LiteRT-LM."""
  file = pathlib.Path(os.path.abspath(path))
  return file.parent.name if file.name == "model.litertlm" else file.name


def _has_backend(config: Any, name: str) -> bool:
  """Returns whether the user has set a backend for a model."""
  try:
    models = config.get("models") or {}
    model = models.get(name) or models.get(other_name(name)) or {}
    return bool(
        model.get("backend") or config.get("default", {}).get("backend")
    )
  except AttributeError:
    return True  # Not as expected. LiteRT-LM says what is wrong.


def _runs_on_gpu(path: str) -> bool:
  """Returns False if the file says that its main model is not for GPUs."""
  try:
    peek = importlib.import_module("litert_lm_builder.litertlm_peek")
    sections = peek.read_litertlm_header(path, io.StringIO()).SectionMetadata()
    for i in range(sections.ObjectsLength()):
      section = sections.Objects(i)
      if (peek.get_model_type(section) or "").lower() != (
          "tf_lite_prefill_decode"
      ):
        continue
      for j in range(section.ItemsLength()):
        item = peek.kvp_to_dict(section.Items(j))
        if item.get("key") == "backend_constraint" and item.get("value"):
          return "gpu" in item["value"].lower()
  except Exception:  # pylint: disable=broad-exception-caught
    pass  # LiteRT-LM reads the file next and says what is wrong.
  return True


def choose(references: Sequence[str]) -> list[str]:
  """Returns those models that should run on the GPU, and says so.

  LiteRT-LM uses the CPU by default, which is several times slower on a Mac.
  Other machines are left to LiteRT-LM. So are models for which the user's
  config file or the model file says where they run.

  Args:
    references: Names of imported models, or paths of .litertlm files.
  """
  if sys.platform != "darwin" or platform.machine() != "arm64":
    return []
  try:
    text = config_file().read_text(encoding="utf-8").strip()
    config = json.loads(text or "{}")
  except FileNotFoundError:
    config = {}
  except (OSError, ValueError):
    return []
  chosen = []
  for reference in references:
    # LiteRT-LM also looks at the imported models first.
    if lm_hf.is_imported(reference):
      name, path = reference, lm_hf.imported_path(reference)
    else:
      name, path = _name_of_file(reference), reference
    if not _has_backend(config, name) and _runs_on_gpu(path):
      chosen.append(reference)
  if chosen:
    click.echo(
        "Using the GPU, which is faster on this Mac. If the model fails or"
        " writes nonsense, use the CPU.",
        err=True,
    )
  return chosen


def warn_if_missing(accelerator: str | None) -> None:
  """Warns if the user asks for a GPU that is not there."""
  if (
      accelerator == "gpu"
      and sys.platform == "linux"
      and not any(glob.glob(p) for p in _LINUX_GPUS)
  ):
    click.secho(
        "Warning: found no GPU on this machine. LiteRT-LM may crash; use the"
        " CPU then.",
        fg="yellow",
        err=True,
    )
