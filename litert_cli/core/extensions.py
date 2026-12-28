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

"""Commands that other installed packages add to `litert`.

A package adds a command with an entry point in its pyproject.toml:

  [project.entry-points."litert_cli.commands"]
  hello = "my_package.cli:hello_cmd"   # a click.Command

After `pip install my-package`, `litert hello` runs it and `litert --help` lists
it. The package is only imported when one of the two needs it. A command of
LiteRT
CLI cannot be replaced: an entry point with its name is ignored.
"""

from __future__ import annotations

from collections.abc import Collection
import importlib.metadata
import re

import click

ENTRY_POINT_GROUP = "litert_cli.commands"

_NAME = re.compile(r"[a-z][a-z0-9-]*")


def find(
    builtin: Collection[str],
) -> dict[str, importlib.metadata.EntryPoint]:
  """Returns the added commands by name, without importing them.

  Args:
    builtin: Names that cannot be used.
  """
  found = {}
  # By package, so that the result is the same everywhere if two have one name.
  points = sorted(
      importlib.metadata.entry_points(group=ENTRY_POINT_GROUP),
      key=lambda p: (p.name, p.value),
  )
  for point in points:
    if _NAME.fullmatch(point.name) and point.name not in builtin:
      found.setdefault(point.name, point)
  return found


def _load(point: importlib.metadata.EntryPoint) -> click.Command:
  command = point.load()
  if not isinstance(command, click.Command):
    raise TypeError(f"{point.value} is not a click command")
  return command


def check(point: importlib.metadata.EntryPoint) -> str | None:
  """Returns why the command of an entry point cannot be used, if so."""
  try:
    _load(point)
    return None
  except Exception as e:  # pylint: disable=broad-exception-caught
    return f"{type(e).__name__}: {e}"


def load(point: importlib.metadata.EntryPoint) -> click.Command:
  """Returns the command of an entry point.

  If the package is broken, the command says so when it runs. `litert --help`
  and all other commands still work.

  Args:
    point: One of the results of `find`.
  """
  reason = check(point)
  if reason is None:
    return _load(point)

  def fail() -> None:
    raise click.ClickException(
        f"Failed to load command '{point.name}' of {_package(point)}: {reason}"
    )

  return click.Command(
      point.name,
      callback=fail,
      help=f"Not available: {_package(point)} cannot be loaded.",
      add_help_option=False,
      context_settings=dict(ignore_unknown_options=True, allow_extra_args=True),
  )


def _package(point: importlib.metadata.EntryPoint) -> str:
  return point.dist.name if point.dist else point.value
