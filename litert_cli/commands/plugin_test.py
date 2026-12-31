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

import hashlib
import http.client
import importlib.metadata
import io
import json
import pathlib
import shutil
import subprocess
import types
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from click import testing
from litert_cli import litert
from litert_cli import runners
from litert_cli.commands import plugin


class _FakeRunner(runners.EngineRunner):
  api_version = runners.API_VERSION

  def match(self, model: str):
    return None

  def load(self, model: str, settings: runners.Settings):
    raise NotImplementedError


def _fake_ep(
    name: str,
    value: str,
    *,
    pkg: str = "litert-fake-runner",
    version: str = "0.1.0",
    loader=lambda: _FakeRunner,
):
  dist = types.SimpleNamespace(name=pkg, version=version)
  return types.SimpleNamespace(
      name=name, value=value, dist=dist, load=loader
  )


class _FakeResponse(io.BytesIO):

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()


class PluginTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.runner_eps: list[object] = []
    self.cmd_eps: list[object] = []
    self.enterContext(
        mock.patch.object(
            importlib.metadata, "entry_points", side_effect=self._entry_points
        )
    )
    self.enterContext(
        mock.patch.object(shutil, "which", return_value="/usr/bin/uv")
    )
    self.subproc = self.enterContext(
        mock.patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0),
        )
    )

  def _entry_points(self, *, group: str = ""):
    if group == runners.ENTRY_POINT_GROUP:
      return list(self.runner_eps)
    if group == "litert_cli.commands":
      return list(self.cmd_eps)
    return []

  def _invoke(
      self,
      *args: str,
      code: int = 0,
      user_input: str | None = None,
      root_args: tuple[str, ...] = (),
  ) -> str:
    result = testing.CliRunner().invoke(
        litert.cli, [*root_args, "plugin", *args], input=user_input
    )
    self.assertEqual(result.exit_code, code, result.output)
    return result.output

  def test_list_empty_and_populated(self):
    out = self._invoke("list")
    self.assertIn("No third-party plugins installed", out)
    self.assertIn("Built-in runners: omni, tensor-api", out)

    self.runner_eps.append(
        _fake_ep("minicpm-o-5.5", "minicpm_runner:MiniCpmRunner")
    )
    out = self._invoke("list")
    self.assertIn("minicpm-o-5.5 (runner)", out)
    self.assertIn("litert-fake-runner==0.1.0", out)

    json_out = self._invoke("list", "--json")
    data = json.loads(json_out)
    self.assertEqual(data["schema"], "litert.plugin.list.v0.1")
    self.assertLen(data["plugins"], 1)
    self.assertEqual(data["plugins"][0]["status"], "ok")

  def test_root_json_rejected_for_install_and_uninstall(self):
    out = self._invoke(
        "install",
        "demo-pkg",
        "--yes",
        code=2,
        root_args=("--json",),
    )
    self.assertIn("does not support --json", out)
    out = self._invoke(
        "uninstall", "demo-pkg", code=2, root_args=("--json",)
    )
    self.assertIn("does not support --json", out)
    self.subproc.assert_not_called()

  def test_install_warns_and_requires_confirmation(self):
    url = "https://example.com/plugins/demo-0.1.0-py3-none-any.whl"
    # Declining confirmation aborts before downloading or calling pip.
    with mock.patch.object(urllib.request.OpenerDirector, "open") as open_url:
      out = self._invoke("install", url, code=1, user_input="n\n")
    self.assertIn("Warning: Plugins execute Python code", out)
    self.assertIn("Only install plugins from sources you trust", out)
    open_url.assert_not_called()
    self.subproc.assert_not_called()

    # Confirming with "y" proceeds.
    with mock.patch.object(
        urllib.request.OpenerDirector,
        "open",
        return_value=_FakeResponse(b"wheel-bytes"),
    ):
      out = self._invoke("install", url, user_input="y\n")
    self.assertIn("Installed plugin: demo-0.1.0-py3-none-any.whl", out)
    self.subproc.assert_called_once()

  def test_install_from_https_wheel_with_sha256(self):
    wheel_bytes = b"fake-wheel-content"
    digest = hashlib.sha256(wheel_bytes).hexdigest()
    url = "https://example.com/plugins/minicpm-0.1.0-py3-none-any.whl"

    def fake_open(opener, req, timeout=30.0):
      del opener, timeout
      self.assertEqual(req.full_url, url)
      return _FakeResponse(wheel_bytes)

    with mock.patch.object(
        urllib.request.OpenerDirector,
        "open",
        autospec=True,
        side_effect=fake_open,
    ):
      out = self._invoke(
          "install", url, f"--sha256={digest}", "--upgrade", "--yes"
      )
    self.assertIn("Warning: Plugins execute Python code", out)
    self.assertIn("Installed plugin: minicpm-0.1.0-py3-none-any.whl", out)
    argv = self.subproc.call_args.args[0]
    self.assertEqual(argv[:3], ["/usr/bin/uv", "pip", "install"])
    self.assertIn("--upgrade", argv)
    self.assertEndsWith(argv[-1], "minicpm-0.1.0-py3-none-any.whl")

    # Bad checksum fails before running pip.
    self.subproc.reset_mock()
    with mock.patch.object(
        urllib.request.OpenerDirector,
        "open",
        autospec=True,
        side_effect=fake_open,
    ):
      err = self._invoke(
          "install", url, "--sha256=" + "0" * 64, "--yes", code=1
      )
    self.assertIn("SHA-256 mismatch", err)
    self.subproc.assert_not_called()

  def test_install_from_remote_index_selects_platform(self):
    wheel_bytes = b"mac-wheel"
    digest = hashlib.sha256(wheel_bytes).hexdigest()
    index = {
        "schema": "0.1",
        "plugins": [{
            "id": "minicpm-o-5.5",
            "version": "0.1.0",
            "packages": [
                {
                    "platform": "any",
                    "arch": "any",
                    "url": "generic-0.1.0-py3-none-any.whl",
                    "sha256": "1" * 64,
                },
                {
                    "platform": "macos",
                    "arch": "arm64",
                    "url": "minicpm-0.1.0-cp312-macosx_arm64.whl",
                    "sha256": digest,
                },
            ],
        }],
    }
    responses = {
        "https://example.com/plugins/index.json": json.dumps(index).encode(),
        "https://example.com/plugins/minicpm-0.1.0-cp312-macosx_arm64.whl": (
            wheel_bytes
        ),
    }

    with (
        mock.patch.object(
            plugin, "_host_platform", return_value=("macos", "arm64")
        ),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            autospec=True,
            side_effect=lambda opener, req, timeout=30.0: _FakeResponse(
                responses[req.full_url]
            ),
        ),
    ):
      out = self._invoke(
          "install", "https://example.com/plugins/index.json", "-y"
      )
    self.assertIn("Installed plugin: minicpm-o-5.5 0.1.0", out)
    self.assertEndsWith(
        self.subproc.call_args.args[0][-1],
        "minicpm-0.1.0-cp312-macosx_arm64.whl",
    )

  def test_install_rejects_non_https_urls_and_redirects(self):
    for bad_url in (
        "http://example.com/plugin-0.1.0-py3-none-any.whl",
        "gs://bucket/plugin-0.1.0-py3-none-any.whl",
    ):
      with self.subTest(bad_url):
        err = self._invoke("install", bad_url, "--yes", code=1)
        self.assertIn("only https:// URLs are allowed", err)

    handler = plugin._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com/a.whl")
    for redirect_target in (
        "http://example.com/a.whl",
        "ftp://example.com/a.whl",
        "file:///etc/passwd",
    ):
      with self.subTest(redirect_target):
        with self.assertRaisesRegex(
            urllib.error.URLError, "disallowed redirect"
        ):
          handler.redirect_request(req, None, 302, "Found", {}, redirect_target)
    self.subproc.assert_not_called()

  def test_download_catches_http_exception(self):
    url = "https://example.com/plugins/demo-0.1.0-py3-none-any.whl"
    with mock.patch.object(
        urllib.request.OpenerDirector,
        "open",
        side_effect=http.client.IncompleteRead(b"partial"),
    ):
      err = self._invoke("install", url, "--yes", code=1)
    self.assertIn("Could not download", err)
    self.subproc.assert_not_called()

  def test_install_rejects_option_injection_and_unverifiable_sha256(self):
    err = self._invoke(
        "install", "-y", "--", "--extra-index-url=https://bad", code=1
    )
    self.assertIn("must not start with '-'", err)

    for direct_url in (
        "demo @ http://evil.example/a.whl",
        "demo @ file:///tmp/a.whl",
        "demo @ https://example.com/a.whl",
    ):
      with self.subTest(direct_url):
        err = self._invoke("install", direct_url, "-y", code=1)
        self.assertIn("Unsupported direct-URL requirement", err)

    digest = "a" * 64
    for source in ("some-pypi-pkg", str(self.dir)):
      with self.subTest(source):
        err = self._invoke(
            "install", source, f"--sha256={digest}", "--yes", code=1
        )
        self.assertIn("--sha256 requires a local file or HTTPS wheel URL", err)
    self.subproc.assert_not_called()

  def test_install_rejects_control_chars_and_invalid_utf8_index(self):
    bad_utf8 = self.dir / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    err = self._invoke("install", str(bad_utf8), "-y", code=1)
    self.assertIn("Invalid JSON in plugin index", err)

    for label, field_patch in (
        ("id_ansi", {"id": "safe\x1b[31mspoof"}),
        ("version_cr", {"version": "0.1.0\r  Source : https://trusted.com"}),
        ("url_ansi", {"url": "https://example.com/a.whl\x1b[2K"}),
    ):
      with self.subTest(label):
        idx_file = self.dir / f"{label}.json"
        pkg = {
            "platform": "any",
            "arch": "any",
            "url": field_patch.get("url", "https://example.com/a.whl"),
        }
        entry = {
            "id": field_patch.get("id", "demo"),
            "version": field_patch.get("version", "0.1.0"),
            "packages": [pkg],
        }
        idx_file.write_text(
            json.dumps({"schema": "0.1", "plugins": [entry]}), encoding="utf-8"
        )
        err = self._invoke("install", str(idx_file), "-y", code=1)
        self.assertIn("control characters are not allowed", err)

    # Unselected plugin IDs in multi-plugin error output are escaped via repr.
    multi_idx = self.dir / "multi_ctrl.json"
    multi_idx.write_text(
        json.dumps({
            "schema": "0.1",
            "plugins": [
                {"id": "good", "version": "0.1.0", "packages": []},
                {"id": "bad\x1b[31m", "version": "0.1.0", "packages": []},
            ],
        }),
        encoding="utf-8",
    )
    err = self._invoke("install", str(multi_idx), "-y", code=1)
    self.assertNotIn("\x1b", err)
    self.assertIn("\\x1b", err)
    self.subproc.assert_not_called()

  def test_uninstall_resolves_without_loading_and_protects_core(self):
    def broken_loader():
      raise RuntimeError("broken plugin should never be imported on uninstall")

    self.runner_eps.extend([
        _fake_ep("broken", "broken:Broken", loader=broken_loader),
        _fake_ep(
            "minicpm-o-5.5",
            "minicpm_runner:MiniCpmRunner",
            pkg="litert-minicpm-o-5-5",
            loader=broken_loader,
        ),
    ])
    out = self._invoke("uninstall", "minicpm-o-5.5")
    self.assertIn("Uninstalled plugin: litert-minicpm-o-5-5", out)
    argv = self.subproc.call_args.args[0]
    self.assertEqual(argv[:3], ["/usr/bin/uv", "pip", "uninstall"])
    self.assertEqual(argv[-1], "litert-minicpm-o-5-5")

    self.subproc.reset_mock()
    for core_pkg in (
        "litert-cli",
        "litert.cli",
        "litert__cli",
        "litert-cli-nightly",
    ):
      with self.subTest(core_pkg):
        err = self._invoke("uninstall", core_pkg, code=1)
        self.assertIn("Refusing to uninstall core package", err)

    for bad_name in ("litert-cli==0.1.0", "litert-cli[extra]", "-y"):
      with self.subTest(bad_name):
        err = self._invoke("uninstall", "--", bad_name, code=1)
        self.assertIn("Invalid plugin package name", err)
    self.subproc.assert_not_called()


if __name__ == "__main__":
  absltest.main()
