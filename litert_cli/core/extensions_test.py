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

"""Commands of other packages in `litert`."""

from __future__ import annotations

import importlib.metadata
import sys
import types
from unittest import mock

from absl.testing import absltest
import click
from click import testing
from litert_cli import litert
from litert_cli.core import extensions

_BUILTIN = [
    "benchmark",
    "catalog",
    "clean",
    "compile",
    "connect",
    "convert",
    "delete",
    "doctor",
    "download",
    "import",
    "list",
    "lm",
    "plugin",
    "quantize",
    "run",
    "serve",
    "verify",
    "visualize",
]


@click.command("hello")
@click.option("--name", default="world")
def _hello(name: str) -> None:
  """Says hello."""
  click.echo(f"hello {name}")


def _points(**values: str):
  return [
      importlib.metadata.EntryPoint(
          name.replace("_", "-"), value, extensions.ENTRY_POINT_GROUP
      )
      for name, value in values.items()
  ]


class ExtensionsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    module = types.ModuleType("litert_hello")
    module.hello = _hello
    module.text = "not a command"
    # mock.patch.dict would also remove the modules that a test imports.
    sys.modules["litert_hello"] = module
    self.addCleanup(sys.modules.pop, "litert_hello")
    self.entry_points = self.enterContext(
        mock.patch.object(importlib.metadata, "entry_points", return_value=[])
    )

  def _run(self, *args: str) -> testing.Result:
    return testing.CliRunner().invoke(litert.cli, args)

  def test_nothing_installed_changes_nothing(self):
    self.assertEqual(litert.cli.list_commands(None), _BUILTIN)
    self.assertIsNone(litert.cli.get_command(None, "hello"))
    result = self._run("hello")
    self.assertEqual(result.exit_code, 2)
    self.assertIn("No such command", result.output)

  def test_an_installed_command_runs_and_is_listed(self):
    self.entry_points.return_value = _points(hello="litert_hello:hello")
    self.assertEqual(
        litert.cli.list_commands(None), sorted([*_BUILTIN, "hello"])
    )
    self.assertIn("Says hello.", self._run("--help").output)
    result = self._run("hello", "--name", "you")
    self.assertEqual((result.exit_code, result.output), (0, "hello you\n"))
    self.assertEqual(self._run("--json", "hello").exit_code, 2)

  def test_it_is_not_imported_for_other_commands(self):
    self.entry_points.return_value = _points(hello="no_such_package:cmd")
    with mock.patch.object(importlib.metadata.EntryPoint, "load") as load:
      self.assertEqual(self._run("run", "--help").exit_code, 0)
      litert.cli.list_commands(None)
    load.assert_not_called()

  def test_builtin_commands_and_bad_names_are_ignored(self):
    points = _points(run="litert_hello:hello", hello="litert_hello:hello")
    points += [
        importlib.metadata.EntryPoint(name, "litert_hello:hello", "")
        for name in ("--help", "He llo", "")
    ]
    self.entry_points.return_value = points
    self.assertEqual(list(extensions.find(_BUILTIN)), ["hello"])
    self.assertIn("MODEL", self._run("run", "--help").output)

  def test_two_packages_with_one_name_give_the_same_result_in_any_order(self):
    points = _points(hello="b:x") + _points(hello="a:x")
    for given in (points, points[::-1]):
      self.entry_points.return_value = given
      self.assertEqual(extensions.find(_BUILTIN)["hello"].value, "a:x")

  def test_a_broken_package_does_not_break_litert(self):
    self.entry_points.return_value = _points(
        gone="no_such_package:cmd", wrong="litert_hello:text"
    )
    result = self._run("--help")
    self.assertEqual(result.exit_code, 0)
    self.assertIn("cannot be loaded", result.output)
    for name, reason in (
        ("gone", "ModuleNotFoundError"),
        ("wrong", "not a click command"),
    ):
      with self.subTest(name):
        result = self._run(name, "--any", "option")
        self.assertEqual(result.exit_code, 1)
        self.assertIn(reason, result.output)


if __name__ == "__main__":
  absltest.main()
