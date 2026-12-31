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

import importlib
import json
import os
import pathlib
import platform
import struct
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
if [ -n "$FAKE_OMNI_NO_VOICES" ]; then
  echo '@@ {"ready": true}'
else
  echo '@@ {"ready": true, "voices": ["af_heart", "bf_emma"]}'
fi
while read -r line; do
  printf '%s\n' "$line" >> "$0.log"
  case "$line" in
    cancel) continue ;;
    *'"bad"'*) echo '@@ {"id": 1, "error": "cannot say this"}'; continue ;;
    *'"crash"'*) echo "out of memory" >&2; exit 1 ;;
    *'"generate_audio": true'*'"system"'*|*'"system"'*'"generate_audio": true'*)
      echo '@@ {"id": 1, "text": "Hello"}'
      echo '@@ {"id": 1, "audio": "AAAAAAAAAAA=", "sample_rate": 24000}' ;;
    *'"generate_audio": false'*)
      echo '@@ {"id": 1, "text": "Text reply"}' ;;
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


_DUMMY_LITERTLM_HEADER = b"LITERTLM" + b"\x00" * 16 + struct.pack("<Q", 64)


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

  def _fake_peek_module(
      self,
      sections: list[tuple[int, str | None]],
      model_oneof: str | None = None,
      custom_type_url: str = "",
  ) -> mock.MagicMock:
    """Returns a fake `litert_lm_builder.litertlm_peek` module."""
    peek = mock.MagicMock()
    peek.schema.AnySectionDataType.Any2AnyMetadataProto = 13
    peek.schema.AnySectionDataType.TFLiteModel = 3
    if model_oneof is not None:
      meta = peek.any2any_metadata_pb2.Any2AnyMetadata.return_value
      meta.any2any_model_type.WhichOneof.return_value = model_oneof
      meta.any2any_model_type.custom_model.type_url = custom_type_url
    else:
      peek.any2any_metadata_pb2 = None
    sec_objs = []
    for dtype, model_type in sections:
      sec = mock.MagicMock()
      sec.DataType.return_value = dtype
      sec.BeginOffset.return_value = 0
      sec.EndOffset.return_value = 0
      sec._model_type = model_type
      sec_objs.append(sec)
    sec_meta = (
        peek.read_litertlm_header.return_value.SectionMetadata.return_value
    )
    sec_meta.ObjectsLength.return_value = len(sec_objs)
    sec_meta.Objects.side_effect = lambda idx: sec_objs[idx]
    peek.get_model_type.side_effect = lambda sec: sec._model_type
    return peek

  def test_any2any_litertlm_autodetect_and_chat_with_audio(self):
    bundle = self.dir / "custom_omni_5_5.litertlm"
    bundle.write_bytes(_DUMMY_LITERTLM_HEADER)
    peek = self._fake_peek_module(
        [
            (13, None),  # Any2AnyMetadataProto
            (3, "tf_lite_llm_backbone"),
            (3, "tf_lite_vision_encoder"),
            (3, "tf_lite_audio_encoder"),
            (3, "tf_lite_tts_projector"),
            (3, "tf_lite_tts_decoder"),
            (3, "tf_lite_audio_vocoder"),
        ],
        model_oneof="minicpm_o",
    )
    with mock.patch.dict(
        sys.modules, {"litert_lm_builder.litertlm_peek": peek}
    ):
      match = runners.find(str(bundle))
      self.assertIsNotNone(match)
      self.assertEqual(match.name, "omni")
      self.assertEqual(
          list(match.info.apis),
          [runners.CHAT_COMPLETIONS],
      )
      chat_fields = match.info.apis[runners.CHAT_COMPLETIONS]
      for f in ("modalities", "audio", "image_url", "input_audio", "tools"):
        self.assertIn(f, chat_fields)

      engine = match.runner.load(str(bundle), runners.Settings("cpu"))
      self.addCleanup(engine.close)
      pieces = list(
          engine.chat_completions({
              "messages": [
                  {"role": "system", "content": "Be brief."},
                  {
                      "role": "user",
                      "content": [
                          {"type": "text", "text": ""},
                          {"type": "text", "text": "Describe"},
                          {
                              "type": "image_url",
                              "image_url": {
                                  "url": "data:image/png;base64,UE5H"
                              },
                          },
                          {
                              "type": "input_audio",
                              "input_audio": {"data": "V0FW", "format": "wav"},
                          },
                      ],
                  },
              ],
              "modalities": ["text", "audio"],
              "audio": {"voice": "af_heart", "format": "wav"},
              "max_completion_tokens": 32,
          })
      )
    self.assertEqual(
        pieces,
        [
            {"content": "Hello"},
            {"audio": bytes(8), "sample_rate": 24000},
            {"finish_reason": "stop"},
        ],
    )
    sent = json.loads(self._logged()[-1])
    self.assertEqual(sent["system"], "Be brief.")
    self.assertEqual(sent["text"], "Describe")
    self.assertEqual(sent["image"], "UE5H")
    self.assertEqual(sent["audio_file"], "V0FW")
    self.assertTrue(sent["generate_audio"])
    self.assertEqual(sent["max_tokens"], 32)
    self.assertIn("--model_name=minicpm-o", self._logged()[0])

  def test_any2any_custom_model_detection_and_multiturn_chat(self):
    bundle = self.dir / "minicpm_o_5_5.litertlm"
    bundle.write_bytes(_DUMMY_LITERTLM_HEADER)
    peek = self._fake_peek_module(
        [
            (13, None),
            (3, "tf_lite_vision_encoder"),
            (3, "tf_lite_audio_encoder"),
            (3, "tf_lite_tts_projector"),
            (3, "tf_lite_tts_decoder"),
            (3, "tf_lite_audio_vocoder"),
        ],
        model_oneof="custom_model",
        custom_type_url="type.googleapis.com/litert.lm.proto.MiniCpmO5_5",
    )
    with mock.patch.dict(
        sys.modules, {"litert_lm_builder.litertlm_peek": peek}
    ):
      match = runners.find(str(bundle))
      self.assertIsNotNone(match)
      chat_fields = match.info.apis[runners.CHAT_COMPLETIONS]
      for field in ("tools", "tool_choice", "modalities", "audio"):
        self.assertIn(field, chat_fields)
      engine = match.runner.load(str(bundle), runners.Settings("cpu"))
      self.addCleanup(engine.close)

    self.assertIn("--model_name=minicpm-o-5.5", self._logged()[0])

    req = {
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Check hours"},
            {
                "role": "assistant",
                "content": "Checking hours now.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_hours", "arguments": "{}"},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "09:00-18:00",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "Summarize with voice"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw=="},
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "UklGRg==", "format": "wav"},
                    },
                ],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "get_hours"}}],
        "tool_choice": {
            "type": "function",
            "function": {"name": "get_hours"},
        },
        "modalities": ["text", "audio"],
        "audio": {"format": "wav", "voice": "af_heart"},
    }
    pieces = list(engine.chat_completions(req))
    self.assertEqual(pieces[0], {"content": "Hello"})
    self.assertEqual(pieces[1]["sample_rate"], 24000)
    self.assertEqual(pieces[-1], {"finish_reason": "stop"})
    sent = json.loads(self._logged()[-1])
    self.assertIn("Be helpful.", sent["system"])
    self.assertIn("Available tools (JSON schema):", sent["system"])
    self.assertIn("get_hours", sent["system"])
    self.assertIn("You must call the tool `get_hours`.", sent["system"])
    self.assertEqual(sent["text"], "Summarize with voice")
    self.assertEqual(sent["image"], "iVBORw==")
    self.assertEqual(sent["audio_file"], "UklGRg==")
    self.assertTrue(sent["generate_audio"])
    self.assertLen(sent["messages"], 4)
    self.assertIn("Checking hours now.", sent["messages"][1]["content"])
    self.assertIn('"get_hours"', sent["messages"][1]["content"])
    self.assertEqual(sent["messages"][2]["role"], "tool")

    # tool_choice="none" omits tool declarations from the system prompt.
    no_tools_payload = omni._chat_to_stdio({  # pylint: disable=protected-access
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "get_hours"}}],
        "tool_choice": "none",
    })
    self.assertNotIn("system", no_tools_payload)

    # PCM16 input_audio accepts a positive int sample_rate and rejects invalid
    # values with ValueError (not TypeError).
    pcm_payload = omni._chat_to_stdio({  # pylint: disable=protected-access
        "messages": [{
            "role": "user",
            "content": [{
                "type": "input_audio",
                "input_audio": {
                    "data": "AAAA",
                    "format": "pcm16",
                    "sample_rate": 16000,
                },
            }],
        }]
    })
    self.assertEqual(pcm_payload["audio"], "AAAA")
    self.assertEqual(pcm_payload["sample_rate"], 16000)

    for bad_rate in (True, 0, -16000, "16000", [16000]):
      with self.subTest(bad_rate=bad_rate):
        with self.assertRaisesRegex(ValueError, "sample_rate"):
          omni._chat_to_stdio({  # pylint: disable=protected-access
              "messages": [{
                  "role": "user",
                  "content": [{
                      "type": "input_audio",
                      "input_audio": {
                          "data": "AAAA",
                          "format": "pcm16",
                          "sample_rate": bad_rate,
                      },
                  }],
              }]
          })

  def test_any2any_incomplete_tts_bundle_is_chat_only(self):
    bundle = self.dir / "partial_omni.litertlm"
    bundle.write_bytes(_DUMMY_LITERTLM_HEADER)
    for label, sections in (
        (
            "decoder_only",
            [
                (13, None),
                (3, "tf_lite_llm_backbone"),
                (3, "tf_lite_tts_decoder"),
            ],
        ),
        ("no_model_types", [(13, None)]),
    ):
      with self.subTest(label):
        peek = self._fake_peek_module(sections)
        with mock.patch.dict(
            sys.modules, {"litert_lm_builder.litertlm_peek": peek}
        ):
          match = runners.find(str(bundle))
          self.assertIsNotNone(match)
          self.assertEqual(list(match.info.apis), [runners.CHAT_COMPLETIONS])
          chat_fields = match.info.apis[runners.CHAT_COMPLETIONS]
          self.assertNotIn("modalities", chat_fields)
          self.assertNotIn("audio", chat_fields)

  def test_any2any_chat_rejects_invalid_requests_and_duplicate_media(self):
    bundle = self.dir / "custom_omni.litertlm"
    bundle.write_bytes(_DUMMY_LITERTLM_HEADER)
    peek = self._fake_peek_module(
        [
            (13, None),
            (3, "tf_lite_llm_backbone"),
            (3, "tf_lite_vision_encoder"),
            (3, "tf_lite_audio_encoder"),
            (3, "tf_lite_tts_projector"),
            (3, "tf_lite_tts_decoder"),
            (3, "tf_lite_audio_vocoder"),
        ],
        model_oneof="minicpm_o",
    )
    with mock.patch.dict(
        sys.modules, {"litert_lm_builder.litertlm_peek": peek}
    ):
      engine = self._load(str(bundle))
    for label, req, msg in (
        (
            "system_only",
            {"messages": [{"role": "system", "content": "Only system"}]},
            "At least one non-system message",
        ),
        (
            "two_images",
            {
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,QQ=="},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,Qg=="},
                        },
                    ],
                }]
            },
            "at most one image_url",
        ),
        (
            "two_audio_mixed",
            {
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "QQ==", "format": "pcm16"},
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "Qg==", "format": "wav"},
                        },
                    ],
                }]
            },
            "at most one input_audio",
        ),
        (
            "text_modality_with_audio",
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "modalities": ["text"],
                "audio": {"voice": "af_heart", "format": "wav"},
            },
            "audio requires 'audio' in modalities",
        ),
        (
            "non_string_system",
            {
                "messages": [
                    {
                        "role": "system",
                        "content": [{
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,QQ=="},
                        }],
                    },
                    {"role": "user", "content": "Hi"},
                ]
            },
            "system message content must be text",
        ),
        (
            "unsupported_part_type",
            {
                "messages": [{
                    "role": "user",
                    "content": [{"type": "audio", "data": "QQ=="}],
                }]
            },
            "Unsupported content part type",
        ),
    ):
      with self.subTest(label), self.assertRaisesRegex(ValueError, msg):
        next(engine.chat_completions(req))

  def test_empty_voices_rejects_file_paths(self):
    with mock.patch.dict(os.environ, FAKE_OMNI_NO_VOICES="1"):
      engine = self._load(_KOKORO)
      for bad_voice in ("/etc/passwd", "../voice", "local.wav", "a/b"):
        with self.subTest(bad_voice):
          with self.assertRaisesRegex(ValueError, "plain voice name"):
            next(engine.audio_speech({"input": "Hi", "voice": bad_voice}))
      pieces = list(engine.audio_speech({"input": "Hi", "voice": "Chelsie"}))
      self.assertLen(pieces, 2)
      self.assertEqual(json.loads(self._logged()[-1])["voice"], "Chelsie")

  def test_real_litertlm_peek_contract(self):
    builder_mod = None
    for prefix in (
        "litert_lm_builder",
        "google3.third_party.odml.litert_lm.python.litert_lm_builder",
    ):
      try:
        builder_mod = importlib.import_module(f"{prefix}.litertlm_builder")
        break
      except ImportError:
        continue
    if builder_mod is None:
      self.skipTest("litert_lm_builder is not installed.")
    meta_path = self.dir / "any2any.textproto"
    meta_path.write_text("any2any_model_type { minicpm_o {} }\n")
    dummy_tflite = self.dir / "dummy.tflite"
    dummy_tflite.write_bytes(b"TFL3\x00\x00\x00\x00")

    full_bundle = self.dir / "renamed_omni_5_5.litertlm"
    builder = builder_mod.LitertLmFileBuilder()
    builder.add_any2any_metadata(str(meta_path))
    for section in (
        "tf_lite_text_embedder",
        "tf_lite_llm_backbone",
        "tf_lite_vision_encoder",
        "tf_lite_audio_encoder",
        "tf_lite_tts_projector",
        "tf_lite_tts_decoder",
        "tf_lite_audio_vocoder",
    ):
      builder.add_tflite_model(str(dummy_tflite), section)
    with full_bundle.open("wb") as f:
      builder.build(f)

    # Incomplete bundle (missing vocoder) stays chat-only without audio output.
    chat_only_bundle = self.dir / "chat_only_omni.litertlm"
    b2 = builder_mod.LitertLmFileBuilder()
    b2.add_any2any_metadata(str(meta_path))
    for section in (
        "tf_lite_text_embedder",
        "tf_lite_llm_backbone",
        "tf_lite_tts_projector",
        "tf_lite_tts_decoder",
    ):
      b2.add_tflite_model(str(dummy_tflite), section)
    with chat_only_bundle.open("wb") as f:
      b2.build(f)

    match = runners.find(str(full_bundle))
    self.assertIsNotNone(match)
    self.assertEqual(match.name, "omni")
    self.assertEqual(list(match.info.apis), [runners.CHAT_COMPLETIONS])
    chat_fields = match.info.apis[runners.CHAT_COMPLETIONS]
    for f in ("modalities", "audio", "image_url", "input_audio", "tools"):
      self.assertIn(f, chat_fields)
    engine = match.runner.load(str(full_bundle), runners.Settings("cpu"))
    self.addCleanup(engine.close)
    launch = self._logged()[0]
    self.assertIn("--serve_stdio", launch)
    self.assertIn("--model_name=minicpm-o", launch)
    self.assertIn(f"--model_path={full_bundle}", launch)
    self.assertIn("--backend=cpu", launch)

    match2 = runners.find(str(chat_only_bundle))
    self.assertIsNotNone(match2)
    self.assertEqual(list(match2.info.apis), [runners.CHAT_COMPLETIONS])
    self.assertNotIn("modalities", match2.info.apis[runners.CHAT_COMPLETIONS])
    self.assertNotIn("audio", match2.info.apis[runners.CHAT_COMPLETIONS])

  def test_non_any2any_litertlm_is_not_matched_by_omni(self):
    llm_bundle = self.dir / "plain_llm.litertlm"
    llm_bundle.write_bytes(_DUMMY_LITERTLM_HEADER)
    peek = self._fake_peek_module([
        (5, None),  # LlmMetadataProto
        (3, "tf_lite_prefill_decode"),
    ])
    with mock.patch.dict(
        sys.modules, {"litert_lm_builder.litertlm_peek": peek}
    ):
      self.assertIsNone(runners.find(str(llm_bundle)))

  def test_malformed_litertlm_header_bounds_skips_peek(self):
    peek = mock.MagicMock()
    for label, header_end in (("underflow", 16), ("oversized", 10**9)):
      with self.subTest(label):
        bad = self.dir / f"bad_{label}.litertlm"
        bad.write_bytes(
            b"LITERTLM" + b"\x00" * 16 + struct.pack("<Q", header_end)
        )
        with mock.patch.dict(
            sys.modules, {"litert_lm_builder.litertlm_peek": peek}
        ):
          self.assertIsNone(runners.find(str(bad)))
    peek.read_litertlm_header.assert_not_called()

if __name__ == "__main__":
  absltest.main()
