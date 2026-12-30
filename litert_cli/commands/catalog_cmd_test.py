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

"""Tests for `litert catalog` CLI subcommands."""

import http.client
import json
import pathlib
from unittest import mock

from absl.testing import absltest
from click import testing
from litert_cli import litert
from litert_cli.core import catalog


class CatalogCommandTest(absltest.TestCase):

  def _run(self, *args: str, code: int = 0) -> testing.Result:
    result = testing.CliRunner().invoke(litert.cli, ["catalog", *args])
    self.assertEqual(result.exit_code, code, result.output)
    return result

  def test_models_json_and_filters(self):
    res = self._run("models", "--task", "chat", "--verified", "--json")
    data = json.loads(res.output)
    self.assertEqual(data["schema"], catalog.SCHEMA)
    self.assertNotEmpty(data["models"])
    self.assertTrue(all(m["task"] == "chat" for m in data["models"]))
    self.assertTrue(all(m["verified"] for m in data["models"]))

    # Root-level `litert --json` works via `core.report`.
    root_res = testing.CliRunner().invoke(
        litert.cli, ["--json", "catalog", "models", "--task", "chat"]
    )
    self.assertEqual(root_res.exit_code, 0, root_res.output)
    self.assertEqual(json.loads(root_res.output)["schema"], catalog.SCHEMA)

  def test_models_text_and_target_variant_display(self):
    res = self._run("models", "--target", "metal")
    self.assertIn("gemma-4-e2b", res.output)
    self.assertNotIn("parakeet-tdt-0.6b", res.output)

    tmp = pathlib.Path(self.create_tempdir().full_path)
    p = tmp / "models.json"
    p.write_text(
        json.dumps({
            "schema": catalog.SCHEMA,
            "updated": "2026-12-30",
            "models": [{
                "id": "m",
                "name": "M",
                "repo": "org/m",
                "task": "chat",
                "variants": [
                    {"file": "m_cpu.litertlm", "targets": ["cpu"]},
                    {"file": "m_metal.litertlm", "targets": ["metal"]},
                ],
            }],
        }),
        encoding="utf-8",
    )
    res = self._run("models", "--catalog-path", str(p), "--target", "metal")
    self.assertIn("m_metal.litertlm", res.output)
    self.assertNotIn("m_cpu.litertlm", res.output)

  def test_resolve_catalog_and_heuristic(self):
    res = self._run("resolve", "qwen4-35b-a3b", "--ram-gb", "32", "--json")
    data = json.loads(res.output)
    self.assertEqual(data["source"], "catalog")
    self.assertEqual(data["file"], "qwen4-35b-a3b-q2.litertlm")

    res = self._run(
        "resolve",
        "org/unlisted",
        "--file",
        "m_int4.litertlm",
        "--file",
        "m_int8.litertlm",
    )
    self.assertIn("m_int8.litertlm", res.output)
    self.assertIn("heuristic", res.output)

  def test_resolve_validation_and_strict_url(self):
    for bad in ("0", "-4", "nan", "inf"):
      with self.subTest(bad):
        self._run("resolve", "gemma-4-e2b", "--ram-gb", bad, code=2)

    tmp = pathlib.Path(self.create_tempdir().full_path)
    missing = (tmp / "missing.json").as_uri()
    self._run("models", "--catalog-url", missing, code=1)
    self._run("models", "--catalog-path", "", code=2)
    self._run("models", "--catalog-url", "   ", code=2)
    self._run("models", "--catalog-path", "", "--catalog-url", "", code=2)
    with mock.patch.object(
        catalog, "load", side_effect=http.client.BadStatusLine("bad")
    ):
      self._run("models", "--catalog-url", "https://example.com/m.json", code=1)

    res = self._run(
        "resolve",
        "org/chips",
        "--file",
        "m_Qualcomm_SM8650.litertlm",
        "--file",
        "m_MediaTek_MT6993.litertlm",
        code=1,
    )
    self.assertIn("ambiguous", res.output)


if __name__ == "__main__":
  absltest.main()
