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

import os
import pathlib
from unittest import mock

from absl.testing import absltest
import click
from click import testing
from litert_cli import litert
from litert_cli.commands import lm_hf
from litert_cli.core import android_utils
from litert_cli.core import constants


class LmStoreTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.lm_dir = self.dir / "lm"
    self.enterContext(
        mock.patch.dict(os.environ, LITERT_LM_DIR=str(self.lm_dir))
    )
    for name, folder in (
        ("LITERT_CLI_CACHE_DIR", "cli"),
        ("LITERT_MODELS_CACHE_DIR", "cli/models"),
        ("LITERT_CLI_ROOT", "cli/root"),
    ):
      self.enterContext(
          mock.patch.object(constants, name, str(self.dir / folder))
      )

  def _download(self, repo: str) -> pathlib.Path:
    """Makes the files that `litert-lm import` makes for a repo."""
    cached = self.lm_dir / "cache" / "huggingface" / repo / "m.litertlm"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"x" * 2_000_000)
    model = pathlib.Path(lm_hf.imported_path(repo))
    model.parent.mkdir(parents=True)
    os.link(cached, model)
    (model.parent / "model.litertlm.xnnpack_cache").write_bytes(b"x" * 500_000)
    return cached

  def _litert(self, *args: str, code: int = 0, answer: str = "") -> str:
    result = testing.CliRunner().invoke(litert.cli, args, input=answer)
    self.assertEqual(result.exit_code, code, result.output)
    return result.output

  def test_list(self):
    self.assertNotIn("Language models", self._litert("list"))
    self._download("org/a")
    output = self._litert("list")
    self.assertIn("No managed models found", output)
    self.assertRegex(output, r"org/a +2\.5 MB")
    for name in ("org/a", "org--a"):
      self.assertIn("model.litertlm (2.0 MB)", self._litert("list", name))
    self.assertNotIn("Language models", self._litert("list", "typo"))

  def test_delete_frees_the_space(self):
    link = self._download("org/a")
    other = self._download("org/b")
    self.assertIn("Aborted", self._litert("delete", "org/a", answer="n\n"))
    self.assertTrue(link.exists())
    self.assertIn("2.5 MB", self._litert("delete", "org/a", "-y"))
    self.assertFalse(link.parent.exists())
    self.assertTrue(other.exists())
    self.assertNotIn("org/a", self._litert("list"))
    self.assertIn("org/b", self._litert("list"))
    self._litert("delete", "org/b", "-y")
    self.assertEqual([p for p in self.lm_dir.rglob("*") if not p.is_dir()], [])
    self._litert("delete", "org/b", "-y", code=1)

  def test_delete_takes_the_managed_model_first(self):
    link = self._download("org/a")
    managed = self.dir / "cli" / "models" / "org__a"
    managed.mkdir(parents=True)
    self._litert("delete", "org/a", "-y")
    self.assertFalse(managed.exists())
    self.assertTrue(link.exists())

  def test_an_import_has_no_link(self):
    path = pathlib.Path(lm_hf.imported_path("mine"))
    path.parent.mkdir(parents=True)
    path.touch()
    self._litert("delete", "mine", "-y")
    self.assertFalse(path.parent.exists())

  def test_clean_keeps_language_models(self):
    link = self._download("org/a")
    with mock.patch.object(
        android_utils, "check_adb", side_effect=click.ClickException("none")
    ):
      self.assertIn("Kept 1 language model", self._litert("clean", "-y"))
      self.assertTrue(link.exists())
      self._litert("delete", "org/a", "-y")
      self.assertNotIn("Kept", self._litert("clean", "-y"))


if __name__ == "__main__":
  absltest.main()
