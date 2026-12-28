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

"""Command to check the installation of LiteRT CLI."""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses
import importlib.metadata
import os
import pathlib
import platform
import shutil
import sys

import click
from litert_cli.core import constants
from litert_cli.core import deps
from litert_cli.core import extensions
from litert_cli.core import report

_LOW_DISK_GB = 10
# Packages that contain the same files. Installing both breaks both.
_SAME_FILES = (
    "litert-cli",
    "ai-edge-litert",
    "litert-lm",
    "litert-lm-api",
    "litert-torch",
    "litert-quantizer",
)
_CLI_PACKAGES = ("litert-cli", "litert-cli-nightly")
_MARKS = {
    "ok": ("[ok]", "green"),
    "info": ("[--]", None),
    "problem": ("[!!]", "red"),
}


@dataclasses.dataclass(frozen=True)
class Check:
  """One line of the report.

  Attributes:
    name: What was checked.
    status: `ok`, `info` (missing, but only needed for some commands) or
      `problem`.
    detail: What was found.
    fix: What to do about a problem.
  """

  name: str
  status: str
  detail: str
  fix: str = ""


def _version(dist: str) -> str | None:
  try:
    return importlib.metadata.version(dist)
  except importlib.metadata.PackageNotFoundError:
    return None


def _python() -> Check:
  in_venv = sys.prefix != sys.base_prefix
  return Check(
      "Python",
      "ok",
      f"{platform.python_version()} on {platform.system()}"
      f" {platform.machine()}{'' if in_venv else ', no virtual environment'}",
  )


def _packages() -> Iterator[Check]:
  """Yields the installed version of each package and conflicts."""
  for name in _SAME_FILES[:2]:
    versions = [
        f"{dist} {version}"
        for dist in (name, f"{name}-nightly")
        if (version := _version(dist))
    ]
    yield Check(
        name, "ok" if versions else "info", ", ".join(versions) or "no package"
    )
  for name in _SAME_FILES:
    if _version(name) and _version(f"{name}-nightly"):
      yield Check(
          f"{name} twice",
          "problem",
          f"{name} and {name}-nightly contain the same files",
          f"pip uninstall {name} {name}-nightly, then install one of them",
      )


def _program() -> Iterator[Check]:
  """Yields a problem if packages disagree about what `litert` starts."""
  scripts = importlib.metadata.entry_points(group="console_scripts")
  others = sorted({
      p.dist.name
      for p in scripts
      if p.name == "litert" and p.dist and p.dist.name not in _CLI_PACKAGES
  })
  if others:
    names = ", ".join(others)
    yield Check(
        "litert program",
        "problem",
        f"{names} installs one as well; the package installed last wins",
        f"pip uninstall {names}, or use a separate virtual environment",
    )


def _extras() -> Iterator[Check]:
  """Yields which optional parts are there."""
  for extra, command in (
      ("lm", "litert lm"),
      ("convert", "litert convert"),
      ("quantize", "litert quantize"),
      ("compile", "litert compile"),
      ("visualize", "litert visualize"),
  ):
    if deps.is_extra_installed(extra):
      yield Check(command, "ok", "ready")
    else:
      yield Check(command, "info", "installs its packages on first use")


def _litert_lm() -> Iterator[Check]:
  if deps.is_extra_installed("lm") and not shutil.which("litert-lm"):
    folder = pathlib.Path(sys.prefix) / (
        "Scripts" if os.name == "nt" else "bin"
    )
    yield Check(
        "litert-lm program",
        "problem",
        "installed, but not in PATH; `litert lm` needs it",
        f"add {folder} to PATH, or activate the virtual environment",
    )


def _adb() -> Check:
  adb = shutil.which("adb")
  return Check(
      "Android",
      "ok" if adb else "info",
      adb or "no adb in PATH; only needed for --android",
  )


def _hugging_face() -> Check:
  import huggingface_hub  # pylint: disable=g-import-not-at-top

  if huggingface_hub.get_token():
    return Check("Hugging Face", "ok", "logged in")
  return Check(
      "Hugging Face", "info", "not logged in; only needed for gated models"
  )


def _disk() -> Check:
  """Checks the free space where models are stored."""
  cache = pathlib.Path(constants.LITERT_CLI_CACHE_DIR)
  existing = next(p for p in (cache, *cache.parents) if p.exists())
  free = shutil.disk_usage(existing).free / 1e9
  detail = f"{free:.0f} GB free for models in {cache}"
  if not os.access(existing, os.W_OK):
    return Check(
        "Disk", "problem", f"cannot write to {existing}", "fix its permissions"
    )
  if free < _LOW_DISK_GB:
    return Check(
        "Disk", "problem", detail, "free some space; `litert list` shows models"
    )
  return Check("Disk", "ok", detail)


def _extensions() -> Iterator[Check]:
  """Yields the commands of other packages."""
  # Imported late: litert.py imports the commands.
  from litert_cli import litert  # pylint: disable=g-import-not-at-top

  for name, point in extensions.find(litert.BUILTIN_COMMANDS).items():
    package = point.dist.name if point.dist else point.value
    error = extensions.check(point)
    if error:
      yield Check(
          f"litert {name}",
          "problem",
          f"from {package}: {error}",
          f"pip install --upgrade {package}, or uninstall it",
      )
    else:
      yield Check(f"litert {name}", "ok", f"from {package}")


def diagnose() -> list[Check]:
  """Returns all checks. Installs, downloads and starts nothing."""
  return [
      _python(),
      *_packages(),
      *_program(),
      *_extras(),
      *_litert_lm(),
      *_extensions(),
      _adb(),
      _hugging_face(),
      _disk(),
  ]


@report.supports_json
@click.command("doctor")
@click.pass_context
def doctor_cmd(ctx: click.Context) -> None:
  """Checks the installation and says how to fix problems.

  Nothing is installed, downloaded or started. The exit code is 1 if there is a
  problem.
  """
  reporter = report.get(ctx)
  checks = diagnose()
  problems = [c for c in checks if c.status == "problem"]
  for check in checks:
    mark, color = _MARKS[check.status]
    reporter.secho(f"{mark} {check.name}: {check.detail}", fg=color)
    if check.fix:
      reporter.echo(f"    To fix: {check.fix}")
  reporter.echo(
      f"\n{len(problems)} problem{'' if len(problems) == 1 else 's'} found."
  )
  reporter.emit(
      "litert.doctor.v1",
      {"ok": not problems, "checks": [dataclasses.asdict(c) for c in checks]},
  )
  if problems:
    ctx.exit(1)
