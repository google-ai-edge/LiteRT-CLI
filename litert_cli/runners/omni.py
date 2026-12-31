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

"""The runner for LiteRT Omni models: speech recognition, speech, images.

Preview. It starts the program `litert-omni-stdio`, which loads a model once and
answers JSON lines. When LiteRT Omni has a Python package, only `_Program` has
to be replaced.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import datetime
import importlib
import io
import json
import os
import pathlib
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

import click
from litert_cli import runners
from litert_cli.core import constants
from litert_cli.core import models

_PROGRAM = "litert-omni-stdio"
_PROGRAM_ENV = "LITERT_OMNI_PROGRAM"
_MARK = "@@ "  # Lines of the program that are answers.
_ANY2ANY_BASE_CHAT_FIELDS = (
    "max_completion_tokens",
    "temperature",
    "top_p",
    "seed",
    "voice",
    "language",
    "tools",
    "tool_choice",
)
_ANY2ANY_TTS_SECTIONS = frozenset((
    "tf_lite_tts_projector",
    "tf_lite_tts_decoder",
    "tf_lite_audio_vocoder",
))
_ANY2ANY_MODEL_NAMES = {
    "minicpm_o": "minicpm-o",
    "qwen_omni": "qwen-omni",
}
_ANY2ANY_CUSTOM_TYPE_NAMES = {
    "MiniCpmO5_5": "minicpm-o-5.5",
}
_MAX_METADATA_PROTO_BYTES = 1024 * 1024
_PLAIN_VOICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclasses.dataclass(frozen=True)
class _Model:
  """A model that the program knows, and where its file is."""

  apis: tuple[tuple[str, tuple[str, ...]], ...]
  program_name: str | None
  repo: str
  revision: str
  file: str
  languages: tuple[str, ...] = ()  # If it only knows these and has no choice.


_MODELS = (
    _Model(
        ((runners.AUDIO_TRANSCRIPTIONS, ("language",)),),
        "whisper-tiny",
        "litert-community/whisper-tiny",
        "9d0bc311c487b282cd37dc846a0a75624e0bcd74",
        "whisper_tiny_30s_i8.litertlm",
    ),
    _Model(
        ((runners.AUDIO_TRANSCRIPTIONS, ("language",)),),
        "moonshine-tiny",
        "litert-community/moonshine-tiny",
        "152d4b5527c532b79cf264a6cf414b7a07978c0b",
        "moonshine_tiny_5s_i8.litertlm",
        languages=("en",),
    ),
    _Model(
        ((runners.AUDIO_TRANSCRIPTIONS, ("language",)),),
        "parakeet-ctc-0.6b",
        "litert-community/parakeet-ctc-0.6b",
        "f10b4adb8ecac38207c2391b5c961aaa4e4d3ea3",
        "parakeet_ctc_0.6b_5s_i8.litertlm",
        languages=("en",),
    ),
    _Model(
        ((runners.AUDIO_TRANSCRIPTIONS, ()),),  # Finds out the language itself.
        "parakeet-tdt-0.6b-v3",
        "litert-community/parakeet-tdt-0.6b-v3",
        "d4eae169c98e8e74706426bf2f81c5402fdf2ae6",
        "parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm",
    ),
    _Model(
        ((runners.AUDIO_TRANSCRIPTIONS, ()),),  # Finds out the language itself.
        "qwen3-asr-0.6b",
        "litert-community/Qwen3-ASR-0.6B",
        "5028edc410addd0f9cf0b35a58a38aeb8bea4604",
        "qwen3_asr_0.6b_5s_i8.litertlm",
    ),
    _Model(
        ((runners.AUDIO_SPEECH, ("voice", "language")),),
        "kokoro",
        "litert-community/Kokoro-82M",
        "8129e71b215716f408fc459ffc4b39cb98c9b8e0",
        "kokoro_int8_fp16.litertlm",
    ),
    _Model(
        ((runners.AUDIO_SPEECH, ("language",)),),
        "qwen3-tts",
        "litert-community/Qwen3-TTS-12Hz-0.6B-Base",
        "074f4d9640011bf2084be8cc87db6f5433d3f859",
        "qwen3_tts_int8_v2.litertlm",
    ),
    _Model(
        ((runners.IMAGES_GENERATIONS, ("size", "steps", "seed")),),
        "bonsai-flux2",
        "litert-community/Bonsai-Image-ternary-4B",
        "06b2190f95c434cfcfb675d5aa2b651301015dbe",
        "bonsai-flux2-4b.litertlm",
    ),
)


# The first letter of a voice of Kokoro stands for its language.
_LANGUAGES = {
    "a": "en-US",
    "b": "en-GB",
    "e": "es",
    "f": "fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-BR",
    "z": "zh-CN",
}


def _threads() -> int:
  """Returns how many threads to use on a CPU.

  One for each core, as most have two logical CPUs. With 16 instead of the 4 of
  the program, Kokoro speaks three times as fast.
  """
  return min(max((os.cpu_count() or 0) // 2, 4), 16)


def _program() -> str:
  """Returns the path of the program."""
  given = os.environ.get(_PROGRAM_ENV)
  if given:
    return given
  folder = pathlib.Path(sys.executable or "").parent
  program = shutil.which(_PROGRAM, path=str(folder)) or shutil.which(_PROGRAM)
  if not program:
    raise runners.Error(
        f"Speech and image models are a preview and need '{_PROGRAM}', which"
        " is not released yet. If you have it, set its path in"
        f" {_PROGRAM_ENV}."
    )
  return program


def _download(model: _Model) -> pathlib.Path:
  """Returns the model file, after downloading it to the cache if needed."""
  folder = models.cache_dir_for_ref(model.repo)
  path = folder / model.file
  if path.is_file():
    return path
  import huggingface_hub  # pylint: disable=g-import-not-at-top

  click.echo(f"Downloading {model.repo}/{model.file}", err=True)
  try:
    huggingface_hub.hf_hub_download(
        model.repo, model.file, revision=model.revision, local_dir=folder
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise runners.Error(f"Could not download {model.repo}: {e}") from e
  # For `litert list` and `litert delete`.
  metadata = folder / "metadata.json"
  if not metadata.exists():
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    about = {
        "model_ref": model.repo,
        "hf_id": model.repo,
        "source": "huggingface",
        "created_at": now,
        "files": [model.file],
        "sub_references": {},
    }
    metadata.write_text(json.dumps(about, indent=2), encoding="utf-8")
  return path


def _names(request: Mapping[str, Any], *names: str) -> dict[str, str]:
  """Returns the fields that are there, which must be text."""
  found = {k: request[k] for k in names if request.get(k) not in (None, "")}
  for name, value in found.items():
    if not isinstance(value, str):
      raise ValueError(f"{name} must be text.")
  return found


def _numbers(request: Mapping[str, Any]) -> dict[str, int]:
  """Returns the numbers for a picture."""
  found = {}
  for name, low, high in (("steps", 1, 1000), ("seed", 0, 2**31 - 1)):
    value = request.get(name)
    if value is None:
      continue
    if type(value) is not int or not low <= value <= high:
      raise ValueError(f"{name} must be a number from {low} to {high}.")
    found[name] = value
  size = request.get("size")
  if size:
    match = re.fullmatch("([1-9][0-9]{0,4})x([1-9][0-9]{0,4})", str(size))
    if not match:
      raise ValueError(f"size must be like 512x512, not {size!r}.")
    found.update(width=int(match[1]), height=int(match[2]))
  return found


def _any2any_program_name(
    path: pathlib.Path, section: Any, peek: Any
) -> str | None:
  """Extracts the registered Omni model name from `Any2AnyMetadataProto`."""
  pb_mod = getattr(peek, "any2any_metadata_pb2", None)
  if pb_mod is None:
    return None
  try:
    begin = int(section.BeginOffset())
    end = int(section.EndOffset())
    if begin < 0 or end < begin or end - begin > _MAX_METADATA_PROTO_BYTES:
      return None
    with path.open("rb") as f:
      f.seek(begin)
      raw = f.read(end - begin)
    meta = pb_mod.Any2AnyMetadata()
    meta.ParseFromString(raw)
    which = meta.any2any_model_type.WhichOneof("model_type")
    if which == "custom_model":
      type_url = str(
          getattr(meta.any2any_model_type.custom_model, "type_url", "")
      )
      type_name = type_url.rsplit(".", 1)[-1].rsplit("/", 1)[-1]
      return _ANY2ANY_CUSTOM_TYPE_NAMES.get(type_name)
  except Exception:  # pylint: disable=broad-exception-caught
    return None
  return _ANY2ANY_MODEL_NAMES.get(which)


def _import_litertlm_peek() -> Any:
  """Imports `litertlm_peek` from OSS or Google3 layout, or returns None."""
  for name in (
      "litert_lm_builder.litertlm_peek",
      "google3.third_party.odml.litert_lm.python.litert_lm_builder.litertlm_peek",
  ):
    try:
      return importlib.import_module(name)
    except ImportError:
      continue
  return None


def _has_bounded_litertlm_header(path: pathlib.Path) -> bool:
  """Verifies `LITERTLM` magic and a bounded header size before peeking."""
  try:
    with path.open("rb") as f:
      prefix = f.read(32)
  except OSError:
    return False
  if len(prefix) < 32 or prefix[:8] != b"LITERTLM":
    return False
  header_end = struct.unpack_from("<Q", prefix, 24)[0]
  return 32 <= header_end <= 32 + _MAX_METADATA_PROTO_BYTES


def _inspect_litertlm_header(
    path: pathlib.Path,
) -> tuple[bool, set[str], str | None] | None:
  """Returns `(is_any2any, model_types, program_name)` via `litertlm_peek`."""
  if not _has_bounded_litertlm_header(path):
    return None
  peek = _import_litertlm_peek()
  if peek is None:
    return None
  try:
    sections = peek.read_litertlm_header(
        str(path), io.StringIO()
    ).SectionMetadata()
    if sections is None:
      return None
    section_types = getattr(
        getattr(peek, "schema", None), "AnySectionDataType", None
    )
    any2any_type = getattr(section_types, "Any2AnyMetadataProto", None)
    tflite_type = getattr(section_types, "TFLiteModel", None)
    is_any2any = False
    any2any_section = None
    model_types: set[str] = set()
    for i in range(sections.ObjectsLength()):
      section = sections.Objects(i)
      if section is None:
        continue
      data_type = section.DataType()
      if any2any_type is not None and data_type == any2any_type:
        is_any2any = True
        any2any_section = section
      if tflite_type is None or data_type == tflite_type:
        model_type = peek.get_model_type(section)
        if model_type:
          model_types.add(str(model_type).lower())
  except Exception:  # pylint: disable=broad-exception-caught
    return None
  program_name = (
      _any2any_program_name(path, any2any_section, peek)
      if any2any_section is not None
      else None
  )
  return is_any2any, model_types, program_name


def _any2any_model_for_path(path: pathlib.Path) -> _Model | None:
  """Returns a dynamic `_Model` if `path` is a local Any2Any `.litertlm`."""
  if path.suffix.lower() != ".litertlm" or not path.is_file():
    return None
  inspected = _inspect_litertlm_header(path)
  if inspected is None:
    return None
  is_any2any, model_types, program_name = inspected
  if not is_any2any:
    return None
  has_tts = _ANY2ANY_TTS_SECTIONS.issubset(model_types)
  has_vision = "tf_lite_vision_encoder" in model_types
  has_audio_in = "tf_lite_audio_encoder" in model_types
  chat_fields = list(_ANY2ANY_BASE_CHAT_FIELDS)
  if has_vision:
    chat_fields.append("image_url")
  if has_audio_in:
    chat_fields.append("input_audio")
  if has_tts:
    chat_fields.extend(("modalities", "audio"))
  return _Model(
      apis=((runners.CHAT_COMPLETIONS, tuple(chat_fields)),),
      program_name=program_name,
      repo=str(path),
      revision="",
      file=path.name,
  )


def _extract_data_url_b64(url: str) -> str:
  """Extracts raw base64 bytes from a `data:...;base64,...` URL."""
  if url.startswith("data:") and ";base64," in url:
    return url.split(";base64,", 1)[1]
  raise ValueError("image_url must be a base64 data: URL.")


def _message_text(content: Any) -> str:
  """Extracts plain text from a string or multimodal message content list."""
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    return "\n".join(
        p["text"] for p in content if p.get("type") == "text" and p.get("text")
    )
  return ""


def _format_tools_prompt(
    tools: Sequence[Mapping[str, Any]], tool_choice: Any
) -> str:
  """Formats OpenAI `tools` and `tool_choice` into a system instruction."""
  lines = [
      "Available tools (JSON schema):",
      json.dumps(list(tools), ensure_ascii=False),
  ]
  if tool_choice == "required":
    lines.append("You must call one of the available tools.")
  elif isinstance(tool_choice, Mapping):
    fn = tool_choice.get("function")
    if isinstance(fn, Mapping) and fn.get("name"):
      lines.append(f"You must call the tool `{fn['name']}`.")
  return "\n".join(lines)


def _chat_to_stdio(request: Mapping[str, Any]) -> dict[str, Any]:
  """Translates an OpenAI `chat_completions` request to `omni_stdio` JSON."""
  payload: dict[str, Any] = {}
  messages = request.get("messages") or []
  system_parts: list[str] = []
  non_system: list[Mapping[str, Any]] = []
  for msg in messages:
    role = msg.get("role", "")
    content = msg.get("content")
    if role == "system":
      if not isinstance(content, str):
        raise ValueError("system message content must be text.")
      if content:
        system_parts.append(content)
      continue
    non_system.append(msg)

  if not non_system:
    raise ValueError("At least one non-system message is required.")

  if len(non_system) > 1:
    # Forward normalized text-only history so `omni_stdio` replays prior turns
    # via `ExtractSystemAndHistoryFromMessages` without duplicating base64.
    history_messages: list[dict[str, str]] = []
    for msg in non_system:
      role = str(msg.get("role", ""))
      parts: list[str] = []
      text = _message_text(msg.get("content"))
      if text:
        parts.append(text)
      if msg.get("tool_calls"):
        parts.append(json.dumps(msg["tool_calls"]))
      history_messages.append({"role": role, "content": "\n".join(parts)})
    payload["messages"] = history_messages

  final_msg = non_system[-1]
  final_content = final_msg.get("content")
  text_parts: list[str] = []
  if isinstance(final_content, str):
    if final_content:
      text_parts.append(final_content)
  elif isinstance(final_content, list):
    for part in final_content:
      ptype = part.get("type")
      if ptype == "text":
        if part.get("text"):
          text_parts.append(part["text"])
      elif ptype == "image_url":
        if "image" in payload:
          raise ValueError(
              "litert-omni-stdio supports at most one image_url per request."
          )
        img_val = part.get("image_url")
        url = img_val.get("url") if isinstance(img_val, dict) else img_val
        if not isinstance(url, str) or not url:
          raise ValueError("image_url part needs a url string.")
        payload["image"] = _extract_data_url_b64(url)
      elif ptype == "input_audio":
        if "audio" in payload or "audio_file" in payload:
          raise ValueError(
              "litert-omni-stdio supports at most one input_audio per request."
          )
        audio_val = part.get("input_audio")
        if not isinstance(audio_val, dict) or not isinstance(
            audio_val.get("data"), str
        ):
          raise ValueError("input_audio part needs a data string.")
        raw_fmt = audio_val.get("format")
        if raw_fmt is not None and not isinstance(raw_fmt, str):
          raise ValueError("input_audio.format must be text.")
        fmt = (raw_fmt or "wav").lower()
        if fmt in ("pcm", "pcm16"):
          payload["audio"] = audio_val["data"]
          if (rate := audio_val.get("sample_rate")) is not None:
            if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
              raise ValueError(
                  "input_audio.sample_rate must be a positive integer."
              )
            payload["sample_rate"] = rate
        else:
          payload["audio_file"] = audio_val["data"]
      else:
        raise ValueError(f"Unsupported content part type: {ptype!r}.")

  tools = request.get("tools")
  tool_choice = request.get("tool_choice")
  if tools and tool_choice != "none":
    system_parts.append(_format_tools_prompt(tools, tool_choice))
  if system_parts:
    payload["system"] = "\n".join(system_parts)
  if text_parts:
    payload["text"] = "\n".join(text_parts)
  modalities = request.get("modalities") or ()
  audio_cfg = request.get("audio")
  generate_audio = "audio" in modalities
  if audio_cfg is not None and not generate_audio:
    raise ValueError("audio requires 'audio' in modalities.")
  payload["generate_audio"] = generate_audio
  voice = (
      audio_cfg.get("voice") if isinstance(audio_cfg, dict) else None
  ) or request.get("voice")
  if voice:
    if not isinstance(voice, str):
      raise ValueError("voice must be text.")
    payload["voice"] = voice
  language = request.get("language")
  if language:
    if not isinstance(language, str):
      raise ValueError("language must be text.")
    payload["language"] = language
  if request.get("max_completion_tokens") is not None:
    payload["max_tokens"] = request["max_completion_tokens"]
  for field in ("temperature", "top_p", "seed"):
    if request.get(field) is not None:
      payload[field] = request[field]
  return payload


class _Program(runners.Engine):
  """The program with one model loaded."""

  def __init__(self, model: _Model, path: pathlib.Path, accelerator: str):
    self._model = model
    argv = [
        _program(),
        "--serve_stdio",
        f"--model_path={path}",
        f"--backend={accelerator}",
        f"--cache_dir={pathlib.Path(constants.LITERT_CLI_CACHE_DIR) / 'omni'}",
        f"--num_threads={_threads()}",
        # Only for GPUs. In half precision, which is hardly faster, some models
        # give black pictures or no text.
        "--gpu_precision=fp32",
    ]
    if model.program_name:
      argv.insert(3, f"--model_name={model.program_name}")
    self._log = tempfile.TemporaryFile()
    try:
      self._process = subprocess.Popen(
          argv,
          stdin=subprocess.PIPE,
          stdout=subprocess.PIPE,
          stderr=self._log,
          encoding="utf-8",
      )
    except OSError as e:
      self._log.close()
      raise runners.Error(f"Cannot start {argv[0]}: {e.strerror}") from e
    try:
      ready = self._answer()
      while "ready" not in ready:
        ready = self._answer()
    except BaseException:
      self.close()
      raise
    self._voices = tuple(ready.get("voices") or ())

  def _answer(self) -> dict[str, Any]:
    """Returns the next answer of the program."""
    for line in self._process.stdout:
      if line.startswith(_MARK):
        return json.loads(line[len(_MARK) :])
    self._process.wait()
    self._log.seek(0)
    log = self._log.read().decode("utf-8", "replace").splitlines()
    # Without lines like `I0000 ...`, which only inform.
    log = [l for l in log if l.strip() and not re.match(r"[IW]\d{4} ", l)]
    raise runners.Error(
        f"The program for {self._model.repo} ended with exit code"
        f" {self._process.returncode}.\n"
        + "\n".join(log[-3:])
    )

  def _voice(self, options: Mapping[str, Any]) -> dict[str, str]:
    """Returns a voice and a language that fit together, as far as known."""
    voice, language = options.get("voice"), options.get("language")
    if voice is not None:
      if self._voices:
        # Also without the first part, as in the names of OpenAI: `alloy`.
        names = [v for v in self._voices if voice in (v, v.partition("_")[2])]
        # The program would take the path of a voice file as well.
        if not names:
          raise ValueError(
              f"There is no voice '{voice}'. Voices: {', '.join(self._voices)}."
          )
        voice = names[0]
        language = language or _LANGUAGES.get(voice[0])
      elif not _PLAIN_VOICE_RE.fullmatch(voice):
        raise ValueError(f"voice must be a plain voice name, not {voice!r}.")
    elif language is not None and self._voices:
      voice = next(
          (v for v in self._voices if _LANGUAGES.get(v[0]) == language), None
      )
    found = {"voice": voice, "language": language}
    return {k: v for k, v in found.items() if v is not None}

  def _say(self, line: str) -> None:
    try:
      self._process.stdin.write(line + "\n")
      self._process.stdin.flush()
    except OSError:
      pass  # `_answer` says why the program ended.

  def _ask(self, request: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Yields the answers to one request."""
    self._say(json.dumps({"id": 1, **request}))
    answer = {}
    try:
      while "finish" not in (answer := self._answer()):
        if "error" in answer:
          raise ValueError(str(answer["error"]))
        yield answer
    except GeneratorExit:
      # It stops after its next piece, which is not for the next request.
      self._say("cancel")
      while not {"finish", "error"} & set(answer):
        answer = self._answer()
      raise

  def chat_completions(
      self, request: Mapping[str, Any]
  ) -> Iterator[dict[str, Any]]:
    payload = _chat_to_stdio(request)
    if "voice" in payload or "language" in payload:
      payload.update(
          self._voice({
              k: payload[k] for k in ("voice", "language") if k in payload
          })
      )
    emitted = False
    for answer in self._ask(payload):
      if "text" in answer and answer["text"]:
        emitted = True
        yield {"content": answer["text"]}
      if "audio" in answer:
        emitted = True
        yield {
            "audio": base64.b64decode(answer["audio"]),
            "sample_rate": answer["sample_rate"],
        }
    if not emitted:
      yield {"content": "", "finish_reason": "stop"}
    else:
      yield {"finish_reason": "stop"}

  def audio_transcriptions(
      self, request: Mapping[str, Any]
  ) -> Iterator[dict[str, Any]]:
    sound = base64.b64encode(request["file"]).decode("ascii")
    names = _names(request, "language")
    known = self._model.languages
    if known:
      language = names.pop("language", None)
      if language and language.lower().split("-")[0] not in known:
        raise ValueError(f"language can only be {' or '.join(known)}.")
    for answer in self._ask({"audio_file": sound, **names}):
      yield {"text": answer.get("text", "")}

  def audio_speech(
      self, request: Mapping[str, Any]
  ) -> Iterator[dict[str, Any]]:
    voice = self._voice(_names(request, "voice", "language"))
    for answer in self._ask(
        {"text": request["input"], "generate_audio": True, **voice}
    ):
      if "audio" in answer:
        yield {
            "audio": base64.b64decode(answer["audio"]),
            "sample_rate": answer["sample_rate"],
        }

  def images_generations(
      self, request: Mapping[str, Any]
  ) -> Iterator[dict[str, Any]]:
    for answer in self._ask({"text": request["prompt"], **_numbers(request)}):
      if "image" in answer:
        yield {"image": base64.b64decode(answer["image"])}

  def close(self) -> None:
    try:
      self._process.stdin.close()  # The program ends when its stdin does.
      self._process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
      self._process.kill()
      self._process.wait()
    self._process.stdout.close()
    self._log.close()


class OmniRunner(runners.EngineRunner):
  """Runs the models of LiteRT Omni."""

  api_version = 1

  def _find(self, model: str) -> tuple[_Model, pathlib.Path | None] | None:
    """Returns the model for a repo id or a file, and the file if given."""
    path = pathlib.Path(model).expanduser()
    for known in _MODELS:
      if model.lower() == known.repo.lower():
        return known, None
      if path.name == known.file and path.is_file():
        return known, path
    dynamic = _any2any_model_for_path(path)
    if dynamic is not None:
      return dynamic, path
    return None

  def match(self, model: str) -> runners.ModelInfo | None:
    found = self._find(model)
    if not found:
      return None
    return runners.ModelInfo(apis=dict(found[0].apis))

  def load(self, model: str, settings: runners.Settings) -> runners.Engine:
    known, path = self._find(model)
    accelerator = settings.accelerator
    if accelerator is None:
      # Several times faster than the CPU for speech and pictures.
      is_mac = sys.platform == "darwin" and platform.machine() == "arm64"
      accelerator = "gpu" if is_mac else "cpu"
    _program()  # Before a long download.
    return _Program(known, path or _download(known), accelerator)
