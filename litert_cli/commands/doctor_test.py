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

from __future__ import annotations

import collections
import importlib.metadata
import json
import shutil
import sys
import types
from unittest import mock

from absl.testing import absltest
import click
from click import testing
import huggingface_hub
from litert_cli import litert
from litert_cli.commands import doctor
from litert_cli.core import constants
from litert_cli.core import extensions


def _runner() -> testing.CliRunner:
  """A runner that keeps stdout and stderr apart across click versions."""
  try:
    return testing.CliRunner(mix_stderr=False)  # click < 8.2
  except TypeError:
    return testing.CliRunner()


class DoctorTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.versions = {
        "litert-cli-nightly": "0.5",
        "ai-edge-litert-nightly": "2",
        "litert-lm-nightly": "0.2",
    }
    self.real_version = importlib.metadata.version
    self.programs = {"litert-lm": "/bin/litert-lm"}
    self.free = 100e9
    usage = collections.namedtuple("usage", "total used free")
    for target, name, new in (
        (importlib.metadata, "version", self._version),
        (
            importlib.metadata,
            "entry_points",
            lambda group: self.points.get(group, []),
        ),
        (shutil, "which", self.programs.get),
        (shutil, "disk_usage", lambda _: usage(1, 1, self.free)),
        (huggingface_hub, "get_token", lambda: None),
        (constants, "IS_INTERNAL_ENV", False),
        (constants, "LITERT_CLI_CACHE_DIR", self.create_tempdir().full_path),
    ):
      self.enterContext(mock.patch.object(target, name, new))
    self.points = {}

  def _version(self, dist: str) -> str:
    if dist in self.versions:
      return self.versions[dist]
    if "litert" in dist or dist == "ai-edge-model-explorer":
      raise importlib.metadata.PackageNotFoundError(dist)
    return self.real_version(dist)  # Imports of other packages may ask.

  def _run(self, *args: str, code: int = 0) -> testing.Result:
    result = _runner().invoke(litert.cli, [*args, "doctor"])
    self.assertEqual(result.exit_code, code, result.output)
    return result

  def test_a_good_installation(self):
    output = self._run().output
    self.assertIn("[ok] litert-cli: litert-cli-nightly 0.5", output)
    self.assertIn("[ok] litert lm: ready", output)
    self.assertIn("[--] litert convert: installs its packages", output)
    self.assertIn("0 problems found.", output)

  def test_problems_have_a_fix(self):
    self.versions["litert-lm"] = "0.1"
    self.programs.clear()
    self.free = 1e9
    checks = {c.name: c for c in doctor.diagnose() if c.status == "problem"}
    self.assertCountEqual(
        checks, ["litert-lm twice", "litert-lm program", "Disk"]
    )
    for name, check in checks.items():
      with self.subTest(name):
        self.assertNotEmpty(check.fix)
    self.assertIn("3 problems found.", self._run(code=1).output)

  def test_json(self):
    document = json.loads(self._run("--json").stdout)
    self.assertEqual(document["schema"], "litert.doctor.v1")
    self.assertTrue(document["ok"])
    self.assertEqual(document["checks"][0]["name"], "Python")
    self.free = 0
    document = json.loads(self._run("--json", code=1).stdout)
    self.assertFalse(document["ok"])

  def test_two_packages_with_the_program(self):
    self.points["console_scripts"] = [
        mock.Mock(dist=types.SimpleNamespace(name=dist))
        for dist in ("litert-cli-nightly", "litert-other", "numpy")
    ]
    for point, name in zip(
        self.points["console_scripts"], ("litert", "litert", "f2py")
    ):
      point.name = name
    output = self._run(code=1).output
    self.assertIn("litert program: litert-other installs one", output)
    self.assertIn("1 problem found.", output)

  def test_commands_of_other_packages(self):
    module = types.ModuleType("litert_hello")
    module.hello = click.Command("hello")
    sys.modules["litert_hello"] = module
    self.addCleanup(sys.modules.pop, "litert_hello")
    self.points[extensions.ENTRY_POINT_GROUP] = [
        importlib.metadata.EntryPoint(name, value, extensions.ENTRY_POINT_GROUP)
        for name, value in (
            ("hello", "litert_hello:hello"),
            ("gone", "no_such_package:cmd"),
            ("run", "no_such_package:cmd"),  # Ignored, so it is no problem.
        )
    ]
    output = self._run(code=1).output
    self.assertIn("[ok] litert hello: from litert_hello:hello", output)
    self.assertIn("[!!] litert gone: from no_such_package:cmd: Mod", output)
    self.assertIn("1 problem found.", output)


if __name__ == "__main__":
  absltest.main()
