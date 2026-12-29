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

import contextlib
import json
import os
import pathlib
import platform
import subprocess
import sys
from unittest import mock

from absl.testing import absltest
from click import testing
from litert_cli import litert
from litert_cli.commands import lm_device
from litert_cli.commands import lm_hf
from litert_cli.commands import serve
from litert_cli.core import constants
from litert_cli.core import deps

_NOTE = "Using the GPU"


class LmDeviceTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.enterContext(
        mock.patch.dict(os.environ, LITERT_LM_DIR=str(self.dir / "home"))
    )
    self.enterContext(
        mock.patch.object(constants, "LITERT_CLI_CACHE_DIR", str(self.dir))
    )
    self.enterContext(
        mock.patch.object(deps, "ensure_extra", return_value=True)
    )
    self.enterContext(mock.patch.object(serve, "_check_address"))
    self.enterContext(
        mock.patch.object(subprocess, "run", side_effect=AssertionError)
    )
    self.litert_lm = self.enterContext(
        mock.patch.object(serve, "run_litert_lm")
    )
    self._machine("darwin", "arm64")
    for name in ("org--a", "b"):
      path = pathlib.Path(lm_hf.imported_path(name))
      path.parent.mkdir(parents=True)
      path.write_text(name)

  def _machine(self, system: str, processor: str):
    self.enterContext(mock.patch.object(sys, "platform", system))
    self.enterContext(
        mock.patch.object(platform, "machine", return_value=processor)
    )

  def _litert(self, *args: str) -> tuple[list[str], str]:
    result = testing.CliRunner().invoke(litert.cli, args)
    self.assertEqual(result.exit_code, 0, result.output)
    return self.litert_lm.call_args.args[0], result.output

  def _served(self, *args: str) -> dict[str, str]:
    command, _ = self._litert("serve", *args)
    if "--config" not in command:
      return {}
    models = json.loads(pathlib.Path(command[-1]).read_text())["models"]
    return {k: v["backend"] for k, v in models.items() if "backend" in v}

  def test_a_mac_uses_the_gpu(self):
    command, output = self._litert("run", "org/a", "--prompt=Hi")
    self.assertEqual(command[-4:-2], ["--backend", "gpu"])
    self.assertIn(_NOTE, output)
    self.assertEqual(self._served("org/a"), {"org/a": "gpu"})
    self.assertEqual(self._served(), {"org--a": "gpu", "b": "gpu"})

  def test_the_user_decides(self):
    command, output = self._litert("run", "b", "--cpu")
    self.assertEqual(command[-4:-2], ["--backend", "cpu"])
    self.assertNotIn(_NOTE, output)
    self.assertEqual(self._served("b", "--accelerator=cpu"), {"b": "cpu"})
    config = lm_device.config_file()
    config.write_text('{"models": {"org/a": {"backend": "cpu"}}}')
    self.assertEqual(self._litert("run", "org/a")[0], ["run", "--", "org/a"])
    self.assertEqual(self._served(), {"org/a": "cpu", "b": "gpu"})
    for text in ('{"default": {"backend": "cpu"}}', "[]", "{"):
      config.write_text(text)
      self.assertEqual(self._litert("run", "b")[0], ["run", "--", "b"])

  def test_an_empty_config_decides_nothing(self):
    lm_device.config_file().write_text(" \n")
    self.assertIn("--backend", self._litert("run", "b")[0])
    self.assertEqual(self._served("b"), {"b": "gpu"})

  def test_the_user_decides_for_files(self):
    for file, name in (
        ("m.litertlm", "m.litertlm"),
        ("org--c/model.litertlm", "org/c"),
        ("org--c/model.litertlm", "org--c"),
    ):
      with self.subTest(name):
        path = self.dir / file
        path.parent.mkdir(exist_ok=True)
        path.touch()
        lm_device.config_file().write_text(
            json.dumps({"models": {name: {"backend": "cpu"}}})
        )
        self.assertNotIn("--backend", self._litert("run", str(path))[0])

  def test_a_file_does_not_hide_an_imported_model(self):
    self.enterContext(contextlib.chdir(self.dir))
    pathlib.Path("b").touch()
    with mock.patch.object(
        lm_device, "_runs_on_gpu", return_value=True
    ) as runs_on_gpu:
      self._served("b")
    runs_on_gpu.assert_called_once_with(lm_hf.imported_path("b"))

  def test_the_model_file_decides(self):
    for constraint, expected in (
        ("cpu", False),
        ("cpu,gpu", True),
        (None, True),
    ):
      peek = mock.MagicMock()
      sections = peek.read_litertlm_header.return_value.SectionMetadata()
      sections.ObjectsLength.return_value = 1
      sections.Objects.return_value.ItemsLength.return_value = 1
      peek.get_model_type.return_value = "TF_LITE_PREFILL_DECODE"
      peek.kvp_to_dict.return_value = {
          "key": "backend_constraint",
          "value": constraint,
      }
      with self.subTest(constraint):
        with mock.patch.dict(
            sys.modules, {"litert_lm_builder.litertlm_peek": peek}
        ):
          self.assertEqual("--backend" in self._litert("run", "b")[0], expected)

  def test_other_machines_are_as_before(self):
    for machine in (("linux", "x86_64"), ("darwin", "x86_64")):
      with self.subTest(machine):
        self._machine(*machine)
        command, output = self._litert("run", "b")
        self.assertEqual(command, ["run", "--", "b"])
        self.assertNotIn(_NOTE, output)
        self.assertEmpty(self._served())

  def test_a_missing_gpu_is_reported(self):
    self._machine("linux", "x86_64")
    for gpus, expected in (([], True), (["/dev/dri/renderD128"], False)):
      with self.subTest(gpus):
        with mock.patch.object(lm_device.glob, "glob", return_value=gpus):
          for args in (("run", "b", "--gpu"), ("serve", "--accelerator=gpu")):
            output = self._litert(*args)[1]
            self.assertEqual("found no GPU" in output, expected)


if __name__ == "__main__":
  absltest.main()
