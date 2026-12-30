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
from collections.abc import Iterator, Mapping
import dataclasses
import datetime
import json
import os
import pathlib
import platform
import re
import shutil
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


@dataclasses.dataclass(frozen=True)
class _Model:
  """A model that the program knows, and where its file is."""

  api: str
  program_name: str
  repo: str
  revision: str
  file: str
  fields: tuple[str, ...]  # What a request may set.
  languages: tuple[str, ...] = ()  # If it only knows these and has no choice.


_MODELS = (
    _Model(
        runners.AUDIO_TRANSCRIPTIONS,
        "whisper-tiny",
        "litert-community/whisper-tiny",
        "9d0bc311c487b282cd37dc846a0a75624e0bcd74",
        "whisper_tiny_30s_i8.litertlm",
        ("language",),
    ),
    _Model(
        runners.AUDIO_TRANSCRIPTIONS,
        "moonshine-tiny",
        "litert-community/moonshine-tiny",
        "152d4b5527c532b79cf264a6cf414b7a07978c0b",
        "moonshine_tiny_5s_i8.litertlm",
        ("language",),
        languages=("en",),
    ),
    _Model(
        runners.AUDIO_TRANSCRIPTIONS,
        "parakeet-ctc-0.6b",
        "litert-community/parakeet-ctc-0.6b",
        "f10b4adb8ecac38207c2391b5c961aaa4e4d3ea3",
        "parakeet_ctc_0.6b_5s_i8.litertlm",
        ("language",),
        languages=("en",),
    ),
    _Model(
        runners.AUDIO_TRANSCRIPTIONS,
        "parakeet-tdt-0.6b-v3",
        "litert-community/parakeet-tdt-0.6b-v3",
        "d4eae169c98e8e74706426bf2f81c5402fdf2ae6",
        "parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm",
        (),  # It finds out the language itself.
    ),
    _Model(
        runners.AUDIO_TRANSCRIPTIONS,
        "qwen3-asr-0.6b",
        "litert-community/Qwen3-ASR-0.6B",
        "5028edc410addd0f9cf0b35a58a38aeb8bea4604",
        "qwen3_asr_0.6b_5s_i8.litertlm",
        (),  # It finds out the language itself.
    ),
    _Model(
        runners.AUDIO_SPEECH,
        "kokoro",
        "litert-community/Kokoro-82M",
        "8129e71b215716f408fc459ffc4b39cb98c9b8e0",
        "kokoro_int8_fp16.litertlm",
        ("voice", "language"),
    ),
    _Model(
        runners.AUDIO_SPEECH,
        "qwen3-tts",
        "litert-community/Qwen3-TTS-12Hz-0.6B-Base",
        "074f4d9640011bf2084be8cc87db6f5433d3f859",
        "qwen3_tts_int8_v2.litertlm",
        ("language",),
    ),
    _Model(
        runners.IMAGES_GENERATIONS,
        "bonsai-flux2",
        "litert-community/Bonsai-Image-ternary-4B",
        "06b2190f95c434cfcfb675d5aa2b651301015dbe",
        "bonsai-flux2-4b.litertlm",
        ("size", "steps", "seed"),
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


class _Program(runners.Engine):
  """The program with one model loaded."""

  def __init__(self, model: _Model, path: pathlib.Path, accelerator: str):
    self._model = model
    argv = [
        _program(),
        "--serve_stdio",
        f"--model_path={path}",
        f"--model_name={model.program_name}",
        f"--backend={accelerator}",
        f"--cache_dir={pathlib.Path(constants.LITERT_CLI_CACHE_DIR) / 'omni'}",
        f"--num_threads={_threads()}",
        # Only for GPUs. In half precision, which is hardly faster, some models
        # give black pictures or no text.
        "--gpu_precision=fp32",
    ]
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
      # Also without the first part, as in the names of OpenAI: `alloy`.
      names = [v for v in self._voices if voice in (v, v.partition("_")[2])]
      # The program would take the path of a voice file as well.
      if not names:
        raise ValueError(
            f"There is no voice '{voice}'. Voices: {', '.join(self._voices)}."
        )
      voice = names[0]
      language = language or _LANGUAGES.get(voice[0])
    elif language is not None:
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
    path = pathlib.Path(model)
    for known in _MODELS:
      if model.lower() == known.repo.lower():
        return known, None
      if path.name == known.file and path.is_file():
        return known, path
    return None

  def match(self, model: str) -> runners.ModelInfo | None:
    found = self._find(model)
    if not found:
      return None
    return runners.ModelInfo(apis={found[0].api: found[0].fields})

  def load(self, model: str, settings: runners.Settings) -> runners.Engine:
    known, path = self._find(model)
    accelerator = settings.accelerator
    if accelerator is None:
      # Several times faster than the CPU for speech and pictures.
      is_mac = sys.platform == "darwin" and platform.machine() == "arm64"
      accelerator = "gpu" if is_mac else "cpu"
    _program()  # Before a long download.
    return _Program(known, path or _download(known), accelerator)
