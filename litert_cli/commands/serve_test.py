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

import json
import os
import pathlib
import shutil
import socket
import subprocess
from unittest import mock

from absl.testing import absltest
from click import testing
from litert_cli import litert
from litert_cli import runners
from litert_cli.commands import lm_device
from litert_cli.commands import lm_hf
from litert_cli.commands import serve
from litert_cli.core import constants
from litert_cli.core import deps


class ServeTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.enterContext(
        mock.patch.dict(os.environ, LITERT_LM_DIR=str(self.dir / "home"))
    )
    self.enterContext(
        mock.patch.object(deps, "ensure_extra", return_value=True)
    )
    self.enterContext(
        mock.patch.object(shutil, "which", return_value="litert-lm")
    )
    self.calls = []
    self.exit_codes = {}
    self.enterContext(
        mock.patch.object(subprocess, "run", side_effect=self._litert_lm)
    )
    self.enterContext(mock.patch.object(os, "execv", self._execv))
    self.check_address = serve._check_address  # pylint: disable=protected-access
    self.enterContext(mock.patch.object(serve, "_check_address"))
    self.enterContext(mock.patch.object(lm_device, "choose", return_value=[]))
    self.inspect_repo = self.enterContext(
        mock.patch.object(lm_hf, "inspect_repo")
    )

  def _litert_lm(self, command: list[str], **unused_kwargs):
    """Does what litert-lm does with the files."""
    self.calls.append(command[1:])
    if command[1:3] == ["import", "--"]:
      target = pathlib.Path(lm_hf.imported_path(command[4]))
      target.parent.mkdir(parents=True)
      os.link(command[3], target)
    return subprocess.CompletedProcess(
        command, self.exit_codes.get(command[1], 0)
    )

  def _execv(self, program: str, command: list[str]):
    self.assertEqual(program, command[0])
    raise SystemExit(self._litert_lm(command).returncode)

  def _file(self, name: str) -> str:
    path = self.dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(name)
    return str(path)

  def _run(self, *args: str, code: int = 0) -> str:
    result = testing.CliRunner().invoke(litert.cli, ["serve", *args])
    self.assertEqual(result.exit_code, code, result.output)
    return result.output

  def test_imported_models_are_served(self):
    output = self._run()
    self.assertEqual(
        self.calls, [["serve", "--host", "127.0.0.1", "--port", "9379"]]
    )
    self.assertIn("API: http://127.0.0.1:9379/v1", output)
    self.assertNotIn("Warning", output)

  def test_a_file_is_imported_once(self):
    path = self._file("small.litertlm")
    output = self._run(path)
    self.assertIn("Models: small", output)
    self.assertIn("start this with --context-window", output)
    self.assertEqual(self.calls[0], ["import", "--", path, "small"])
    self.calls.clear()
    self.assertIn("Models: small", self._run(path))
    self.assertIn("Models: small", self._run("small"))
    self.assertEqual({c[0] for c in self.calls}, {"serve"})

  def test_a_copy_of_the_file_is_the_same_model(self):
    # What litert-lm makes if its folder is on another disk.
    path = self._file("small.litertlm")
    self._run(path)
    copy = lm_hf.imported_path("small")
    os.remove(copy)
    shutil.copy(path, copy)
    self.assertIn("Models: small", self._run(path))

  def test_a_bundle_folder_names_its_model(self):
    self._run(self._file("mine/model.litertlm"))
    self.assertEqual(self.calls[0][3], "mine")

  def test_another_model_is_not_replaced(self):
    self._run(self._file("a/same.litertlm"))
    self.calls.clear()
    output = self._run(self._file("b/same.litertlm"), code=1)
    self.assertIn("Another model is imported as 'same'", output)
    self.assertEmpty(self.calls)

  def test_a_repo_with_a_bundle_is_downloaded(self):
    self.inspect_repo.return_value = lm_hf.RepoInfo(
        "org/m", "r", ("README.md", "m.litertlm")
    )
    self._run("org/m", "--port=8000", "--host=::1")
    self.assertEqual(
        self.calls,
        [
            [
                "import",
                "--from-huggingface-repo",
                "org/m",
                "--",
                "m.litertlm",
                "org/m",
            ],
            ["serve", "--host", "::1", "--port", "8000"],
        ],
    )

  def test_the_general_file_is_chosen(self):
    for files, expected in (
        (("m-gpu.litertlm", "m.litertlm", "m_Google_Tensor_G5.litertlm"), "m"),
        (("m_1-web.litertlm", "m-1.litertlm", "m1-Intel_LNL.litertlm"), "m-1"),
        (("m_int8.litertlm", "m_int8_mt6989.litertlm"), "m_int8"),
        (("m_f32.litertlm", "m_int8.litertlm", "m_int4.litertlm"), "m_int8"),
        (("only_Qualcomm_SM8750.litertlm",), "only_Qualcomm_SM8750"),
    ):
      with self.subTest(files):
        self.calls.clear()
        self.inspect_repo.return_value = lm_hf.RepoInfo("org/m", "r", files)
        output = self._run("org/m")
        self.assertEqual("Using" in output, len(files) > 1)
        self.assertEqual(self.calls[0][4], f"{expected}.litertlm")

  def test_a_checkpoint_is_not_converted(self):
    for files, hint in (
        (("config.json", "model.safetensors"), "`litert convert org/m`"),
        (("README.md",), "org/m has no .litertlm file."),
    ):
      with self.subTest(files):
        self.inspect_repo.return_value = lm_hf.RepoInfo("org/m", "r", files)
        output = self._run("org/m", code=1)
        self.assertIn(hint, output)
        self.assertEqual("convert" in output, "config.json" in files)
    self.assertEmpty(self.calls)

  def test_catalog_short_name_resolves_to_repo(self):
    repo = "litert-community/gemma-4-E2B-it-litert-lm"
    self.inspect_repo.return_value = lm_hf.RepoInfo(
        repo, "r", ("gemma-4-E2B-it.litertlm",)
    )
    output = self._run("gemma-4-e2b")
    self.assertIn(repo, output)
    self.assertEqual(self.calls[0][2], repo)
    self.assertEqual(self.calls[0][4], "gemma-4-E2B-it.litertlm")

  def test_models_that_cannot_be_served(self):
    self.inspect_repo.return_value = lm_hf.RepoInfo(
        "org/m",
        "r",
        ("m_Qualcomm_SM8650.litertlm", "m_MediaTek_MT6993.litertlm"),
    )
    for model, message in (
        (
            "org/m",
            "--from-huggingface-repo org/m m_MediaTek_MT6993.litertlm NAME",
        ),
        ("missing.litertlm", "Model file not found"),
        ("typo", "No model 'typo'"),
    ):
      with self.subTest(model):
        self.assertIn(message, self._run(model, code=1))
    self.inspect_repo.side_effect = lm_hf.HubUnreachableError("offline")
    self.assertIn("offline", self._run("org/m", code=1))
    self.assertEmpty(self.calls)

  def test_failures_of_litert_lm(self):
    self.exit_codes = {"serve": 3}
    self._run(code=3)
    self.exit_codes = {"import": 1}
    self.assertIn(
        "Could not import", self._run(self._file("x.litertlm"), code=1)
    )
    self.enterContext(mock.patch.object(shutil, "which", return_value=None))
    with self.assertRaisesRegex(Exception, "executable not found"):
      serve.litert_lm()  # pylint: disable=protected-access

  def test_settings_override_a_copy_of_the_config(self):
    self.enterContext(
        mock.patch.object(
            constants, "LITERT_CLI_CACHE_DIR", str(self.dir / "cache")
        )
    )
    path = self._file("small.litertlm")
    options = ("--context-window=32768", "--accelerator=gpu")
    values = {"max_num_tokens": 32768, "backend": "gpu"}
    self.assertIn("--context-window 32768", self._run(path, *options))
    config = self.dir / "cache" / "serve-9379.json"
    self.assertEqual(self.calls[-1][-2:], ["--config", str(config)])
    self.assertEqual(
        json.loads(config.read_text()), {"models": {"small": values}}
    )

    mine = {"default": {"seed": 1}, "models": {"small": {"top_k": 5}}}
    user_config = self.dir / "home" / "config.json"
    user_config.write_text(json.dumps(mine))
    self._run("small", *options, "--port=1")
    self.assertEqual(
        json.loads((self.dir / "cache" / "serve-1.json").read_text()),
        {"default": {"seed": 1}, "models": {"small": {"top_k": 5, **values}}},
    )
    self._run(*options)  # For all models.
    self.assertEqual(
        json.loads(config.read_text()),
        {
            "default": {"seed": 1, **values},
            "models": {"small": {"top_k": 5, **values}},
        },
    )
    self.assertEqual(json.loads(user_config.read_text()), mine)
    for text in ("{", "[]"):
      user_config.write_text(text)
      self.assertIn("Cannot read", self._run(*options, code=1))
    pathlib.Path(lm_hf.imported_path("org/m")).parent.mkdir()
    pathlib.Path(lm_hf.imported_path("org/m")).write_text("m")
    for models, expected in (
        ("null", {"org/m": values}),
        ('{"org--m": {"top_k": 5}}', {"org--m": {"top_k": 5, **values}}),
    ):
      user_config.write_text('{"models": %s}' % models)
      self._run("org/m", *options)
      self.assertEqual(json.loads(config.read_text()), {"models": expected})
    user_config.write_text('{"models": {"org/m": {"top_k": 5}}}')
    self._run("org--m", *options)
    self.assertEqual(
        json.loads(config.read_text()),
        {"models": {"org/m": {"top_k": 5, **values}}},
    )

  def test_the_command_for_agents_has_the_address_if_needed(self):
    for args, expected in (
        (("--host=localhost",), False),
        (("--host=::1",), True),
        (("--port=8000",), True),
    ):
      with self.subTest(args):
        output = self._run("--context-window=32768", *args)
        self.assertEqual("--base-url" in output, expected)

  def test_wrong_ports(self):
    for port in ("0", "-1", "70000"):
      self.assertIn("--port", self._run(f"--port={port}", code=2))

  def test_a_port_in_use_is_reported_before_anything_else(self):
    with socket.create_server(("127.0.0.1", 0)) as s:
      port = s.getsockname()[1]
      with mock.patch.object(serve, "_check_address", self.check_address):
        self._run("org/m", f"--port={port}", "--host=localhost", code=1)
        output = self._run("org/m", f"--port={port}", code=1)
    self.assertIn(f"Cannot listen on 127.0.0.1:{port}", output)
    self.assertIn("--port", output)
    self.inspect_repo.assert_not_called()
    self.assertEmpty(self.calls)

  def test_speech_models_get_a_server_in_front(self):
    info = runners.ModelInfo(apis={runners.AUDIO_SPEECH: ()})
    match = runners.Match("fake", mock.Mock(), info)
    self.enterContext(
        mock.patch.object(
            runners,
            "find",
            side_effect=lambda m: match if m == "org/v" else None,
        )
    )
    serve_media = self.enterContext(mock.patch.object(serve, "_serve_media"))
    ensure = self.enterContext(mock.patch.object(serve.deps, "ensure_extra"))
    output = self._run("org/v", "--host=0.0.0.0", "--port=8000")
    self.assertIn("Models: org/v", output)
    self.assertNotIn("coding agent", output)
    serve_media.assert_called_once_with(
        "0.0.0.0", 8000, {"org/v": match}, runners.Settings(), None
    )
    self.assertEmpty(self.calls)
    ensure.assert_not_called()

    self._run("org/v", self._file("small.litertlm"), "--accelerator=cpu")
    host, port, media, settings, args = serve_media.call_args.args
    self.assertEqual((host, port), ("127.0.0.1", 9379))
    self.assertEqual(settings, runners.Settings(accelerator="cpu"))
    self.assertEqual(list(media), ["org/v"])
    self.assertEqual(
        args(1234)[:5], ["serve", "--host", "127.0.0.1", "--port", "1234"]
    )
    self.assertEndsWith(args(1234)[-1], "serve-9379.json")
    self.assertEqual({c[0] for c in self.calls}, {"import"})

  def test_settings_for_the_models_of_runners(self):
    info = runners.ModelInfo({runners.CHAT_COMPLETIONS: ()}, ["weights"])
    match = runners.Match("fake", mock.Mock(), info)
    find = self.enterContext(
        mock.patch.object(runners, "find", return_value=match)
    )
    serve_media = self.enterContext(mock.patch.object(serve, "_serve_media"))
    output = self._run(
        "org/v", "--context-window=99", "--model-params=weights=int8"
    )
    self.assertIn("--model org/v --context-window 99", output)
    self.assertEqual(
        serve_media.call_args.args[3],
        runners.Settings(context_window=99, options={"weights": "int8"}),
    )
    output = self._run("org/v", "--model-params=color=red", code=2)
    self.assertIn("use KEY=VALUE with weights", output)
    find.return_value = None
    output = self._run("org/v", "--model-params=weights=int8", code=2)
    self.assertIn("no model here has settings", output)

  def test_two_models_cannot_have_one_name(self):
    match = runners.Match("a", mock.Mock(), runners.ModelInfo({}))
    self.enterContext(
        mock.patch.object(
            runners, "find", side_effect=lambda m: match if m == "small" else None
        )
    )
    output = self._run(self._file("small.litertlm"), "small", code=2)
    self.assertIn("small is the name of two models", output)

  def test_models_only_get_their_own_settings(self):
    info = runners.ModelInfo({"audio_speech": ()}, settings=["weights"])
    match = runners.Match("a", mock.Mock(), info)
    settings = runners.Settings("gpu", 99, {"weights": "int8", "color": "red"})
    self.assertEqual(
        serve._settings_for(match, settings),  # pylint: disable=protected-access
        runners.Settings("gpu", 99, {"weights": "int8"}),
    )

  def test_a_server_of_a_runner(self):
    runner = mock.Mock(spec=runners.ServerRunner)
    info = runners.ModelInfo({runners.CHAT_COMPLETIONS: ()})
    match = runners.Match("fake", runner, info)
    self.enterContext(mock.patch.object(runners, "find", return_value=match))
    process = self.enterContext(
        mock.patch.object(serve.server_process, "ServerProcess")
    )
    server = self.enterContext(mock.patch.object(serve.media_server, "Server"))
    self.enterContext(mock.patch.object(serve.signal, "signal"))
    output = self._run("org/m", "--context-window=32768", "--accelerator=gpu")
    self.assertIn("--model org/m --context-window 32768", output)
    process.assert_called_once_with(
        "org/m", runner, runners.Settings("gpu", 32768)
    )
    server.assert_called_once_with(
        "127.0.0.1", 9379, {}, None, {"org/m": process.return_value}
    )
    process.return_value.start.assert_called_once_with()
    process.return_value.close.assert_called_once_with()
    self.assertEmpty(self.calls)

  def test_a_chat_server_does_not_stay_if_this_one_is_stopped(self):
    process = mock.Mock()
    process.poll.return_value = None
    with (
        mock.patch.object(serve.subprocess, "Popen", return_value=process),
        mock.patch.object(
            serve.socket, "create_connection", side_effect=KeyboardInterrupt
        ),
        self.assertRaises(KeyboardInterrupt),
    ):
      serve._start_chat_server(["serve"], 1)  # pylint: disable=protected-access
    process.terminate.assert_called_once_with()

  def test_other_computers_can_connect_only_with_a_warning(self):
    self.assertIn("Warning: everyone", self._run("--host=0.0.0.0"))

  def test_served_model_name_aliases_runner_model(self):
    model_file = self._file("minicpm_o_5_5.litertlm")
    chat_file = self._file("chat.litertlm")
    info = runners.ModelInfo(
        apis={runners.CHAT_COMPLETIONS: ()}, served_name="default-alias"
    )
    match = runners.Match("fake", mock.Mock(spec=runners.EngineRunner), info)
    self.enterContext(
        mock.patch.object(
            runners,
            "find",
            side_effect=lambda m: match if m == model_file else None,
        )
    )
    process = self.enterContext(
        mock.patch.object(serve.runner_process, "Process")
    )
    server = self.enterContext(mock.patch.object(serve.media_server, "Server"))
    self.enterContext(mock.patch.object(serve.signal, "signal"))
    self.enterContext(
        mock.patch.object(
            serve, "_start_chat_server", return_value=mock.Mock(returncode=0)
        )
    )

    # Default alias from ModelInfo.served_name is used when flag is omitted.
    output = self._run(model_file)
    self.assertIn("Models: default-alias", output)
    process.assert_called_once_with(model_file, runners.Settings())
    self.assertIn("default-alias", server.call_args.args[2])

    # Explicit --served-model-name overrides ModelInfo.served_name and works
    # alongside chat models by consuming aliases for runner models only.
    process.reset_mock()
    server.reset_mock()
    output = self._run(
        chat_file, model_file, "--served-model-name=minicpm-o-5.5"
    )
    self.assertIn("Models: chat, minicpm-o-5.5", output)
    process.assert_called_once_with(model_file, runners.Settings())
    self.assertIn("minicpm-o-5.5", server.call_args.args[2])

  def test_served_model_name_validation_and_server_runner_rejection(self):
    self.assertIn(
        "supported for runner models only",
        self._run("--served-model-name=foo", code=2),
    )
    self.assertIn(
        "must not be empty",
        self._run("a", "--served-model-name=   ", code=2),
    )
    self.assertIn(
        "supported for runner models only",
        self._run(
            self._file("small.litertlm"), "--served-model-name=foo", code=2
        ),
    )

    runner_a = self._file("a.litertlm")
    runner_b = self._file("b.litertlm")
    engine_match = runners.Match(
        "eng",
        mock.Mock(spec=runners.EngineRunner),
        runners.ModelInfo(apis={runners.CHAT_COMPLETIONS: ()}),
    )
    server_match = runners.Match(
        "srv",
        mock.Mock(spec=runners.ServerRunner),
        runners.ModelInfo(apis={runners.CHAT_COMPLETIONS: ()}),
    )
    with mock.patch.object(
        runners,
        "find",
        side_effect=lambda m: (
            engine_match
            if m == runner_a
            else (server_match if m == runner_b else None)
        ),
    ):
      self.assertIn(
          "once per runner MODEL",
          self._run(runner_a, runner_b, "--served-model-name=only-one", code=2),
      )
      self.assertIn(
          "Cannot alias ServerRunner",
          self._run(runner_b, "--served-model-name=bad-alias", code=2),
      )


if __name__ == "__main__":
  absltest.main()
