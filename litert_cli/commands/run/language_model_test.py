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
import shutil
import subprocess
from unittest import mock

from absl.testing import absltest
from click import testing
from litert_cli import litert
from litert_cli.commands import lm_device
from litert_cli.commands import lm_hf
from litert_cli.commands import serve
from litert_cli.commands.run import desktop
from litert_cli.core import constants
from litert_cli.core import deps

_FILE = "m.litertlm"


class LanguageModelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.enterContext(
        mock.patch.dict(os.environ, LITERT_LM_DIR=str(self.dir / "home"))
    )
    self.enterContext(
        mock.patch.object(
            constants, "LITERT_MODELS_CACHE_DIR", str(self.dir / "cache")
        )
    )
    self.enterContext(
        mock.patch.object(deps, "ensure_extra", return_value=True)
    )
    self.enterContext(
        mock.patch.object(shutil, "which", return_value="litert-lm")
    )
    self.imports = self.enterContext(
        mock.patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0),
        )
    )
    self.litert_lm = self.enterContext(
        mock.patch.object(serve, "run_litert_lm")
    )
    self.enterContext(mock.patch.object(lm_device, "choose", return_value=[]))
    self.inspect_repo = self.enterContext(
        mock.patch.object(lm_hf, "inspect_repo")
    )

  def _file(self, name: str) -> str:
    path = self.dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(name)
    return str(path)

  def _run(self, *args: str, code: int = 0) -> str:
    result = testing.CliRunner().invoke(litert.cli, ["run", *args])
    self.assertEqual(result.exit_code, code, result.output)
    return result.output

  def test_catalog_short_name_runs_resolved_repo(self):
    repo = "litert-community/gemma-4-E2B-it-litert-lm"
    self.inspect_repo.return_value = lm_hf.RepoInfo(
        repo, "r", ("gemma-4-E2B-it.litertlm",)
    )
    self._run("gemma-4-e2b")
    self.assertEqual(
        self.imports.call_args.args[0][1:],
        [
            "import",
            "--from-huggingface-repo",
            repo,
            "--",
            "gemma-4-E2B-it.litertlm",
            repo,
        ],
    )
    self.litert_lm.assert_called_once_with(["run", "--", repo])

  def test_a_file_runs_where_it_is(self):
    path = self._file(_FILE)
    for args, expected in (
        ((), []),
        (("--prompt", "Hi"), ["--prompt", "Hi"]),
        (("--accelerator=",), []),
        (("--accelerator=gpu", "--gpu"), ["--backend", "gpu"]),
        (("--gpu", "--desktop"), ["--backend", "gpu"]),
        (("--accelerator=CPU",), ["--backend", "cpu"]),
    ):
      with self.subTest(args):
        self._run(path, *args)
        self.litert_lm.assert_called_with(["run", *expected, "--", path])
    self.imports.assert_not_called()

  def test_a_repo_is_imported_first(self):
    self.inspect_repo.return_value = lm_hf.RepoInfo("org/m", "r", (_FILE,))
    self._run("org/m")
    self.assertEqual(
        self.imports.call_args.args[0][1:],
        ["import", "--from-huggingface-repo", "org/m", "--", _FILE, "org/m"],
    )
    self.litert_lm.assert_called_once_with(["run", "--", "org/m"])

  def test_an_imported_model_needs_no_network(self):
    for name in ("small", "org/m"):
      with self.subTest(name):
        path = pathlib.Path(lm_hf.imported_path(name))
        path.parent.mkdir(parents=True)
        path.touch()
        self._run(name)
        self.litert_lm.assert_called_with(["run", "--", name])
    self.inspect_repo.assert_not_called()
    self.imports.assert_not_called()

  def test_a_downloaded_model_is_not_downloaded_again(self):
    pathlib.Path(self._file("cache/org__m/metadata.json")).write_text("{}")
    path = self._file(f"cache/org__m/{_FILE}")
    self._file("cache/org__m/m_Qualcomm_SM8750.litertlm")
    self._run("org/m")
    self.litert_lm.assert_called_once_with(["run", "--", path])
    pathlib.Path(path).unlink()
    self._file("cache/org__m/m_Qualcomm_SM8650.litertlm")
    self.assertIn("for certain chips", self._run("org/m", code=1))
    self.litert_lm.reset_mock()
    self._file("cache/org__m/m_f32.litertlm")
    path = self._file("cache/org__m/m_int8.litertlm")
    self._run("org/m")
    self.litert_lm.assert_called_once_with(["run", "--", path])
    self.inspect_repo.assert_not_called()

  def test_a_converted_model_is_found(self):
    self._file("cache/org__m/variant/convert.log")
    path = pathlib.Path(lm_hf.imported_path("org/m"))
    path.parent.mkdir(parents=True)
    path.touch()
    self._run("org/m")
    self.litert_lm.assert_called_with(["run", "--", "org/m"])
    converted = self._file("cache/org__m/variant/model.litertlm")
    self._run("org/m")
    self.litert_lm.assert_called_with(["run", "--", converted])
    self.inspect_repo.assert_not_called()

  def test_options_that_language_models_do_not_have(self):
    path = self._file(_FILE)
    for option in (
        "--android",
        "--input=1",
        "--iterations=1",
        "--model-params=a=b",
        "--print-tensors",
    ):
      with self.subTest(option):
        output = self._run(path, option, code=2)
        self.assertIn(option.partition("=")[0] + ": not for", output)
    for option in ("--gpu", "--accelerator=gpu"):
      self.assertIn("Choose one", self._run(path, option, "--cpu", code=2))
    self.assertIn("is empty", self._run(path, "--prompt=", code=2))
    output = self._run("org/speech", "--input=a.wav", code=2)
    self.assertIn("No runner knows org/speech, and --input", output)
    self.litert_lm.assert_not_called()

  def test_other_models_are_as_before(self):
    model = self._file("m.tflite")
    with mock.patch.object(desktop, "run_desktop") as run_desktop:
      self._run(model)
      run_desktop.assert_called_once()
      self.assertIn("--prompt is for", self._run(model, "--prompt=a", code=2))
      run_desktop.assert_called_once()
    for name in ("typo", "a/no.tflite", str(self.dir)):
      with self.subTest(name):
        self.assertIn("Model file not found", self._run(name, code=1))
    self.inspect_repo.assert_not_called()
    self.litert_lm.assert_not_called()

  def test_models_that_cannot_run(self):
    self.assertIn("Model file not found", self._run(_FILE, code=1))
    self.inspect_repo.return_value = lm_hf.RepoInfo("org/m", "r", ("a.bin",))
    self.assertIn("has no .litertlm file", self._run("org/m", code=1))
    self.litert_lm.assert_not_called()

  def test_catalog_alias_lookup_and_accelerator_target_filtering(self):
    from litert_cli.commands.run import language_model  # pylint: disable=g-import-not-at-top
    import click  # pylint: disable=g-import-not-at-top

    qwen_dir = self.dir / "qwen"
    qwen_dir.mkdir()
    preferred = qwen_dir / "Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm"
    base = qwen_dir / "Qwen3-0.6B.litertlm"
    preferred.write_bytes(b"a")
    base.write_bytes(b"b")
    repo = "litert-community/Qwen3-0.6B"
    by_alias = language_model.find("small", str(qwen_dir), resolved_hf_id=repo)
    by_repo = language_model.find(repo, str(qwen_dir), resolved_hf_id=repo)
    self.assertEqual(by_alias, str(preferred))
    self.assertEqual(by_repo, str(preferred))

    # Explicit CPU request rejects a GPU-only Gemma 4 E4B artifact; no target
    # still selects it.
    gemma_dir = self.dir / "gemma"
    gemma_dir.mkdir()
    gpu_file = gemma_dir / "gemma-4-E4B-it-gpu.litertlm"
    gpu_file.write_bytes(b"g")
    gemma_repo = "litert-community/gemma-4-E4B-it-litert-lm"
    self.assertEqual(
        language_model.find(gemma_repo, str(gemma_dir)), str(gpu_file)
    )
    with self.assertRaises(click.ClickException):
      language_model.find(gemma_repo, str(gemma_dir), targets=("cpu",))

    # Same accelerator filtering applies on the remote import path.
    self.inspect_repo.return_value = lm_hf.RepoInfo(
        gemma_repo, "r", ("gemma-4-E4B-it-gpu.litertlm",)
    )
    with self.assertRaises(click.ClickException):
      serve.prepare_model(gemma_repo, targets=("cpu",))

    # Invalid LITERT_CATALOG_PATH surfaces as a friendly ClickException.
    from litert_cli.core import catalog  # pylint: disable=g-import-not-at-top

    bad_cat = self.dir / "bad_catalog.json"
    bad_cat.write_text("{not json", encoding="utf-8")
    with mock.patch.dict(os.environ, {catalog.CATALOG_PATH_ENV: str(bad_cat)}):
      with self.assertRaisesRegex(click.ClickException, "Could not load"):
        serve.resolve_catalog_ref("gemma-4-e2b")
      out = self._run("gemma-4-e2b", code=1)
      self.assertIn("Could not load catalog", out)


if __name__ == "__main__":
  absltest.main()
