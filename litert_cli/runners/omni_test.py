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
import platform
import sys
from unittest import mock

from absl.testing import absltest
import huggingface_hub
from litert_cli import runners
from litert_cli.core import constants
from litert_cli.runners import omni

_WHISPER = "litert-community/whisper-tiny"
_KOKORO = "litert-community/Kokoro-82M"
_BONSAI = "litert-community/Bonsai-Image-ternary-4B"

# Answers like the real program, and writes down what it gets.
_FAKE = r"""#!/bin/sh
printf '%s\n' "$*" >> "$0.log"
case "$*" in *--backend=npu*) echo "no NPU here" >&2; exit 1 ;; esac
echo loading
echo '@@ {"ready": true, "voices": ["af_heart", "bf_emma"]}'
while read -r line; do
  printf '%s\n' "$line" >> "$0.log"
  case "$line" in
    cancel) continue ;;
    *'"bad"'*) echo '@@ {"id": 1, "error": "cannot say this"}'; continue ;;
    *'"crash"'*) echo "out of memory" >&2; exit 1 ;;
    *audio_file*)
      echo '@@ {"id": 1, "text": " Hello"}'
      echo '@@ {"id": 1, "text": " there."}' ;;
    *generate_audio*)
      echo '@@ {"id": 1, "audio": "AAAAAAAAAAA=", "sample_rate": 24000}'
      echo '@@ {"id": 1, "audio": "AAAAAAAAAAA=", "sample_rate": 24000}' ;;
    *) echo '@@ {"id": 1, "image": "UE5H", "width": 8, "height": 8}' ;;
  esac
  echo '@@ {"id": 1, "finish": "stop"}'
done
"""


class OmniTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    program = self.dir / "program"
    program.write_text(_FAKE)
    program.chmod(0o755)
    self.log = self.dir / "program.log"
    self.enterContext(
        mock.patch.dict(os.environ, LITERT_OMNI_PROGRAM=str(program))
    )
    self.cache = self.dir / "models"
    self.enterContext(
        mock.patch.object(constants, "LITERT_MODELS_CACHE_DIR", str(self.cache))
    )
    self.download = self.enterContext(
        mock.patch.object(
            huggingface_hub, "hf_hub_download", side_effect=self._download
        )
    )
    self._machine("linux", "x86_64")

  def _machine(self, system: str, processor: str) -> None:
    self.enterContext(mock.patch.object(sys, "platform", system))
    self.enterContext(
        mock.patch.object(platform, "machine", return_value=processor)
    )

  def _download(self, unused_repo, file, *, revision, local_dir):
    self.assertLen(revision, 40)
    pathlib.Path(local_dir).mkdir(parents=True)
    (pathlib.Path(local_dir) / file).touch()

  def _load(self, model: str, accelerator: str | None = None) -> runners.Engine:
    match = runners.find(model)
    self.assertEqual(match.name, "omni")
    loaded = match.runner.load(model, runners.Settings(accelerator))
    self.addCleanup(loaded.close)
    return loaded

  def _logged(self) -> list[str]:
    return self.log.read_text().splitlines()

  def test_apis(self):
    file = self.dir / "kokoro_int8_fp16.litertlm"
    self.assertIsNone(runners.find(str(file)))
    file.touch()
    for model, api in (
        (_WHISPER, runners.AUDIO_TRANSCRIPTIONS),
        (_KOKORO.lower(), runners.AUDIO_SPEECH),
        (str(file), runners.AUDIO_SPEECH),
        (_BONSAI, runners.IMAGES_GENERATIONS),
    ):
      self.assertEqual(list(runners.find(model).info.apis), [api])
    self.assertIsNone(runners.find("litert-community/gemma-4-E2B-it-litert-lm"))

  def test_transcription(self):
    engine = self._load(_WHISPER)
    answer = engine.audio_transcriptions({"file": b"abc", "language": "en"})
    self.assertEqual(list(answer), [{"text": " Hello"}, {"text": " there."}])
    self.assertEqual(
        json.loads(self._logged()[1]),
        {"id": 1, "language": "en", "audio_file": "YWJj"},
    )

  def test_languages(self):
    for model, language, sent in (
        (_WHISPER, "fr", "fr"),
        ("litert-community/moonshine-tiny", "en-US", None),
    ):
      with self.subTest(model):
        engine = self._load(model)
        ask = {"file": b"abc", "language": language}
        list(engine.audio_transcriptions(ask))
        self.assertEqual(json.loads(self._logged()[-1]).get("language"), sent)
    with self.assertRaisesRegex(ValueError, "can only be en"):
      next(engine.audio_transcriptions({"file": b"abc", "language": "fr"}))

  def test_models_that_find_out_the_language_have_no_choice(self):
    info = runners.find("litert-community/parakeet-tdt-0.6b-v3").info
    api = runners.AUDIO_TRANSCRIPTIONS
    with self.assertRaisesRegex(ValueError, "does not know language"):
      runners.check(info, api, {"file": b"abc", "language": "fr"})

  def test_speech_comes_in_pieces_and_the_model_stays_loaded(self):
    engine = self._load(_KOKORO)
    piece = {"audio": bytes(8), "sample_rate": 24000}
    for _ in range(2):
      answer = engine.audio_speech({"input": "Hi", "voice": "af_heart"})
      self.assertEqual(list(answer), [piece, piece])
    self.assertLen(self._logged(), 3)

  def test_the_rest_of_an_answer_is_not_for_the_next_request(self):
    engine = self._load(_KOKORO)
    answer = engine.audio_speech({"input": "Hi"})
    next(answer)
    answer.close()
    self.assertLen(list(engine.audio_speech({"input": "Hi"})), 2)
    self.assertEqual(self._logged()[2], "cancel")

  def test_voice_and_language_fit(self):
    engine = self._load(_KOKORO)
    for fields, voice, language in (
        ({}, None, None),
        ({"voice": "bf_emma"}, "bf_emma", "en-GB"),
        ({"voice": "heart"}, "af_heart", "en-US"),
        ({"language": "en-GB"}, "bf_emma", "en-GB"),
        ({"language": "ja"}, None, "ja"),
    ):
      with self.subTest(fields):
        list(engine.audio_speech({"input": "Hi", **fields}))
        request = json.loads(self._logged()[-1])
        self.assertEqual(request.get("voice"), voice)
        self.assertEqual(request.get("language"), language)

  def test_images(self):
    engine = self._load(_BONSAI)
    answer = engine.images_generations(
        {"prompt": "fox", "size": "256x128", "seed": 0}
    )
    self.assertEqual(list(answer), [{"image": b"PNG"}])
    self.assertEqual(
        json.loads(self._logged()[-1]),
        {"id": 1, "text": "fox", "width": 256, "height": 128, "seed": 0},
    )

  def test_wrong_requests_do_not_reach_the_program(self):
    engine = self._load(_KOKORO)
    for method, request, message in (
        ("audio_speech", {"voice": "/etc/passwd"}, "Voices: af_heart, bf_emma"),
        ("audio_speech", {"voice": {"id": "a"}}, "voice must be text"),
        ("images_generations", {"size": "big"}, "like 512x512"),
        ("images_generations", {"size": "0x64"}, "like 512x512"),
        ("images_generations", {"steps": 0}, "steps must be"),
        ("images_generations", {"seed": [1]}, "seed must be"),
        ("images_generations", {"seed": True}, "seed must be"),
    ):
      with self.subTest(message), self.assertRaisesRegex(ValueError, message):
        ask = getattr(engine, method)
        next(ask({"input": "Hi", "prompt": "fox", **request}))
    self.assertLen(self._logged(), 1)

  def test_errors(self):
    engine = self._load(_KOKORO)
    with self.assertRaisesRegex(ValueError, "cannot say this"):
      next(engine.audio_speech({"input": "bad"}))
    self.assertLen(list(engine.audio_speech({"input": "Hi"})), 2)
    for _ in range(2):
      with self.assertRaisesRegex(runners.Error, "exit code 1.*\n.*memory"):
        next(engine.audio_speech({"input": "crash"}))
    with self.assertRaisesRegex(runners.Error, "no NPU here"):
      self._load(_KOKORO, "npu")

  def test_the_model_is_downloaded_once(self):
    self._load(_KOKORO)
    self._load(_KOKORO)
    self.download.assert_called_once()
    folder = self.cache / "litert-community__Kokoro-82M"
    about = json.loads((folder / "metadata.json").read_text())
    self.assertEqual(about["model_ref"], _KOKORO)
    self.download.side_effect = OSError("offline")
    with self.assertRaisesRegex(runners.Error, "offline"):
      self._load(_WHISPER)

  def test_accelerator(self):
    self._load(_BONSAI)
    self._machine("darwin", "arm64")
    self._load(_BONSAI)
    self._load(_BONSAI, "cpu")
    backends = [
        [a for a in args.split() if a.startswith("--backend")]
        for args in self._logged()
    ]
    self.assertEqual(
        backends, [["--backend=cpu"], ["--backend=gpu"], ["--backend=cpu"]]
    )
    # Without this, some models give black pictures or no text on a GPU.
    self.assertIn("--gpu_precision=fp32", self._logged()[1])

  def test_threads(self):
    for cpus, expected in ((None, 4), (2, 4), (20, 10), (128, 16)):
      with mock.patch.object(os, "cpu_count", return_value=cpus):
        self._load(_KOKORO)
      self.assertIn(f"--num_threads={expected}", self._logged()[-1])

  def test_without_the_program_nothing_is_downloaded(self):
    os.environ.pop("LITERT_OMNI_PROGRAM")
    with mock.patch.object(omni.shutil, "which", return_value=None):
      with self.assertRaisesRegex(runners.Error, "are a preview"):
        self._load(_BONSAI)
    self.download.assert_not_called()


if __name__ == "__main__":
  absltest.main()
