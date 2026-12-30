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

import http.server
import json
import os
import pathlib
import stat
import threading
import tomllib

from absl.testing import absltest
from click import testing
from litert_cli import litert


def _runner() -> testing.CliRunner:
  """A runner that keeps stdout and stderr apart across click versions."""
  try:
    return testing.CliRunner(mix_stderr=False)  # click < 8.2
  except TypeError:
    return testing.CliRunner()


class _Models(http.server.BaseHTTPRequestHandler):

  def do_GET(self):  # pylint: disable=invalid-name
    found = self.path == "/v1/models"
    self.send_response(200 if found else 404)
    self.end_headers()
    models = [{"id": i} for i in self.server.ids]
    self.wfile.write(json.dumps({"data": models}).encode())

  def log_message(self, *args):  # pylint: disable=arguments-differ
    pass


class ConnectTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)

  def _serve(self, *ids: str) -> str:
    server = http.server.HTTPServer(("127.0.0.1", 0), _Models)
    server.ids = ids
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"

  def _run(self, *args: str, code: int = 0) -> testing.Result:
    result = _runner().invoke(litert.cli, ["connect", *args])
    self.assertEqual(result.exit_code, code, result.output)
    return result

  def test_opencode_uses_the_only_model_of_the_server(self):
    url = self._serve("gemma")
    config = json.loads(self._run("opencode", "--base-url", url).stdout)
    self.assertEqual(config["model"], "litert/gemma")
    provider = config["provider"]["litert"]
    self.assertEqual(provider["options"]["baseURL"], f"{url}/v1")
    self.assertEqual(
        provider["models"],
        {
            "gemma": {
                "name": "gemma",
                "limit": {"context": 32768, "output": 8192},
            }
        },
    )
    self.assertNotIn("small_model", config)

  def test_it_asks_which_model_if_there_are_several_or_none(self):
    url = self._serve("a", "b")
    self.assertIn("  - b", self._run("pi", "--base-url", url, code=1).stderr)
    url = self._serve()
    self.assertIn(
        "no models", self._run("pi", "--base-url", url, code=1).stderr
    )

  def test_no_server(self):
    args = ("opencode", "--base-url", "http://127.0.0.1:1")
    self.assertIn("litert serve", self._run(*args, code=1).stderr)
    # A named model needs no server.
    config = json.loads(self._run(*args, "--model", "m").stdout)
    self.assertEqual(config["model"], "litert/m")

  def test_opencode_options(self):
    config = json.loads(
        self._run(
            "opencode",
            "--base-url=http://host:1/v1/",
            "--model=big",
            "--small-model=small",
            "--reasoning-effort=none",
            "--context-window=8192",
            "--api-key=k",
        ).stdout
    )
    self.assertEqual(config["small_model"], "litert/small")
    provider = config["provider"]["litert"]
    self.assertEqual(
        provider["options"], {"baseURL": "http://host:1/v1", "apiKey": "k"}
    )
    for name in ("big", "small"):
      self.assertEqual(
          provider["models"][name],
          {
              "name": name,
              "limit": {"context": 8192, "output": 2048},
              "options": {"reasoningEffort": "none"},
          },
      )
    for option in ("--small-model=s", "--reasoning-effort=low"):
      result = self._run("pi", "--model=m", option, code=2)
      self.assertIn("only work with opencode", result.stderr)

  def test_pi(self):
    result = self._run("pi", "--model=org/m")
    provider = json.loads(result.stdout)["providers"]["litert"]
    self.assertEqual(provider["baseUrl"], "http://127.0.0.1:9379/v1")
    self.assertEqual(provider["models"][0]["id"], "org/m")
    self.assertIn("pi --provider litert --model org/m", result.stderr)
    self.assertIn("litert serve --context-window 32768", result.stderr)

  def test_a_file_is_private_and_not_replaced_by_accident(self):
    path = self.dir / "new" / "opencode.json"
    args = ("opencode", f"--output={path}")
    self._run(*args, "--model=a")
    if os.name != "nt":
      self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
    self.assertIn("--force", self._run(*args, "--model=b", code=1).stderr)
    self.assertEqual(json.loads(path.read_text())["model"], "litert/a")
    self._run(*args, "--model=b", "--force")
    self.assertEqual(json.loads(path.read_text())["model"], "litert/b")

  def test_codex_open_webui_and_list(self):
    res = self._run("codex", "--model=org/m", "--api-key=secret")
    parsed = tomllib.loads(res.stdout)
    self.assertEqual(parsed["model"], "org/m")
    self.assertEqual(parsed["model_provider"], "litert")
    provider = parsed["model_providers"]["litert"]
    self.assertEqual(provider["base_url"], "http://127.0.0.1:9379/v1")
    self.assertEqual(provider["wire_api"], "responses")
    self.assertIn(
        'LITERT_API_KEY="${LITERT_API_KEY:-litert-local}"', res.stderr
    )
    self.assertNotIn("secret", res.stdout)
    self.assertNotIn("secret", res.stderr)

    # Supplementary Unicode characters (outside BMP) round-trip in TOML.
    uni = self._run("codex", "--model=model-🚀")
    self.assertEqual(tomllib.loads(uni.stdout)["model"], "model-🚀")

    res = self._run("open-webui", "--model=org/m", "--api-key=secret-key")
    self.assertIn("OPENAI_API_BASE_URL=http://127.0.0.1:9379/v1", res.stdout)
    self.assertIn("OPENAI_API_KEY=secret-key", res.stdout)
    self.assertIn("DEFAULT_MODELS=org/m", res.stdout)
    self.assertIn("ENABLE_OLLAMA_API=false", res.stdout)
    self.assertIn(
        'OPENAI_API_KEY="${LITERT_API_KEY:-litert-local}"', res.stderr
    )
    self.assertNotIn("secret-key", res.stderr)

    for bad_arg in ("--model=a\nINJECT=1", "--api-key=k\r\nX=1"):
      with self.subTest(bad_arg):
        bad = self._run("open-webui", "--model=m", bad_arg, code=2)
        self.assertIn("newline", bad.stderr)

    res = self._run("list")
    for name in ("opencode", "pi", "codex", "open-webui"):
      self.assertIn(name, res.stdout)

  def test_bad_address(self):
    for url in ("localhost:9379", "file:///etc", ""):
      with self.subTest(url):
        result = self._run("pi", "--model=m", f"--base-url={url}", code=2)
        self.assertIn("not an http", result.stderr)


if __name__ == "__main__":
  absltest.main()
