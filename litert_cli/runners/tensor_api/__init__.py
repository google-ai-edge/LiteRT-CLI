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

"""Runs original checkpoints with the LiteRT Tensor API.

Nothing is converted. The program `tensor_api_stdio` reads `config.json` and the
safetensors of a model, stays loaded, and works with token IDs; the text is
handled here.

Preview: the program is not released yet. Without it, this runner knows no
model.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import importlib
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

from litert_cli import runners

_PROGRAM = "tensor_api_stdio"
_PROGRAM_ENV = "LITERT_TENSOR_API_PROGRAM"
_VERSION = "1"  # Of the lines that the program reads and writes.
_MARK = "@@ "  # Lines of the program that are answers.

# By `model_type` in config.json, the repos of a family as a regular expression.
# The program has to be built with the same families.
_FAMILIES = {
    "gemma4": r"google/gemma-4-E[24]B-it",
    "lfm2": r"LiquidAI/LFM2(\.5)?-(350M|700M|1\.2B)(-Instruct)?",
    "qwen3": r"Qwen/Qwen3-(0\.6B|1\.7B|4B|8B)",
    "qwen3_5": r"Qwen/Qwen3\.5-(0\.8B|2B|4B|9B)",
}
_FIELDS = (
    "max_completion_tokens",
    "reasoning_effort",
    "response_format",
    "seed",
    "temperature",
    "tools",
    "top_k",
    "top_p",
)
_CONTEXT = 4096  # Tokens, if the user does not say.
_WEIGHTS = ("none", "int8", "q4_0")


def _knows(model: str) -> bool:
  """Returns whether this is a repo or a folder of one of the families."""
  if any(re.fullmatch(r, model, re.IGNORECASE) for r in _FAMILIES.values()):
    return True
  try:
    text = (pathlib.Path(model) / "config.json").read_text(encoding="utf-8")
    return json.loads(text).get("model_type") in _FAMILIES
  except (OSError, ValueError, AttributeError):
    return False


def _program() -> str | None:
  """Returns the path of the program, if it is there."""
  given = os.environ.get(_PROGRAM_ENV)
  if given:
    return given
  folder = pathlib.Path(sys.executable or "").parent
  return shutil.which(_PROGRAM, path=str(folder)) or shutil.which(_PROGRAM)


def _conversation() -> Any:
  """Returns the module for text, which needs optional packages."""
  try:
    return importlib.import_module(f"{__name__}.conversation")
  except ImportError as e:
    raise runners.Error(
        f"The Tensor API needs more packages ({e}). Install them with"
        " `pip install litert-cli[tensor-api]`."
    ) from e


class _WrongRequest(ValueError):
  """The program cannot answer the request, and is ready for the next one."""


class _Chat(runners.Engine):
  """The program with one model loaded."""

  def __init__(
      self, folder: pathlib.Path, accelerator: str, context: int, weights: str
  ):
    conversation = _conversation()
    self._new_reader = conversation.Reader
    try:
      self._format = conversation.Format(folder)
    except Exception as e:
      raise runners.Error(f"Cannot read the tokenizer: {e}") from e
    argv = [
        _program(),
        f"--model_dir={folder}",
        f"--backend={accelerator}",
        f"--max_seq_len={context}",
        f"--weights={weights}",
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
      # ready VERSION MODEL_TYPE MAX_SEQ_LEN BACKEND VOCAB_SIZE
      _, version, *about = self._answer()
      if version != _VERSION or len(about) != 4:
        raise runners.Error(
            f"{argv[0]} does not fit this version of LiteRT CLI. Update both."
        )
      self._context, self._vocab_size = int(about[1]), int(about[3])
    except BaseException:
      self.close()
      raise

  def _answer(self) -> list[str]:
    """Returns the words of the next answer of the program."""
    for line in self._process.stdout:
      if line.startswith(_MARK):
        kind, _, rest = line[len(_MARK) :].strip().partition(" ")
        if kind == "wrong":
          raise _WrongRequest(rest)
        if kind == "error":
          raise runners.Error(rest)
        return [kind, *rest.split()]
    code = self._process.wait()
    self._log.seek(0)
    log = self._log.read().decode("utf-8", "replace").strip().splitlines()
    raise runners.Error(
        f"{_PROGRAM} ended with exit code {code}.\n" + "\n".join(log[-3:])
    )

  def _say(self, *words: object) -> None:
    try:
      self._process.stdin.write(" ".join(map(str, words)) + "\n")
      self._process.stdin.flush()
    except OSError:
      pass  # `_answer` says why the program ended.

  def chat_completions(
      self, request: Mapping[str, Any]
  ) -> Iterator[dict[str, Any]]:
    tools = request.get("tools", ())
    thinking = request.get("reasoning_effort", "none") != "none"
    form = request.get("response_format")
    if form and (thinking or tools):
      raise ValueError("JSON answers do not go with tools or thinking.")
    prompt, opening = self._format.tokens(request["messages"], tools, thinking)
    guide = None
    if form:
      schema = {"type": "object"}
      if form["type"] == "json_schema":
        schema = form["json_schema"]["schema"]
      guide = self._format.guide(schema, self._vocab_size)
    self._say(
        "run",
        int(request.get("max_completion_tokens", self._context)),
        float(request.get("temperature", 0)),
        int(request.get("top_k", 0)),
        float(request.get("top_p", 1)),
        int(request.get("seed", 0)),
        int(guide is not None),
        *prompt,
    )
    reader = self._new_reader(self._format, opening, tools)
    count = 0
    ended = cancelled = False
    try:
      while True:
        kind, *rest = self._answer()
        if kind == "mask" and guide is not None:
          stopped = guide.is_stopped()
          self._say(
              "mask", "stop" if stopped else guide.compute_bitmask().hex()
          )
          continue
        if kind == "end" and rest:
          break
        if kind != "token" or not rest or not rest[0].isdecimal():
          # What it says next could be taken for the answer to another request.
          raise runners.Error(f"{_PROGRAM} gave an answer that is wrong.")
        token = int(rest[0])
        if cancelled:
          continue
        if token in self._format.results:  # Not for the model to write.
          self._say("cancel")
          cancelled = True
          continue
        count += 1
        if guide is not None:
          guide.consume_token(token)
        yield from reader.read(token)
      ended = True
    except (_WrongRequest, runners.Error):
      ended = True
      raise
    finally:
      if not ended:  # Nobody wants the rest.
        self._say("cancel")
        while self._answer()[0] != "end":
          pass
    yield from reader.finish()
    yield {
        "finish_reason": "stop" if cancelled else rest[0],
        "usage": {"prompt_tokens": len(prompt), "completion_tokens": count},
    }

  def close(self) -> None:
    try:
      self._process.stdin.close()  # The program ends when its stdin does.
      self._process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
      self._process.kill()
      self._process.wait()
    self._process.stdout.close()
    self._log.close()


class TensorApiRunner(runners.EngineRunner):
  """Runs checkpoints with the program for the Tensor API."""

  api_version = 1

  def match(self, model: str) -> runners.ModelInfo | None:
    if not _program() or not _knows(model):
      return None
    return runners.ModelInfo(
        apis={runners.CHAT_COMPLETIONS: _FIELDS}, settings=("weights",)
    )

  def load(self, model: str, settings: runners.Settings) -> runners.Engine:
    weights = settings.options.get("weights", "none")
    if weights not in _WEIGHTS:
      raise runners.Error(f"weights can be {', '.join(_WEIGHTS)}.")
    accelerator = settings.accelerator
    if accelerator == "npu":
      raise runners.Error("The Tensor API runs on the CPU or the GPU.")
    if accelerator is None:
      is_mac = sys.platform == "darwin" and platform.machine() == "arm64"
      accelerator = "gpu" if is_mac else "cpu"
    _conversation()  # Before a long download.
    folder = model
    if not os.path.isdir(model):
      import huggingface_hub  # pylint: disable=g-import-not-at-top

      try:
        folder = huggingface_hub.snapshot_download(
            model, allow_patterns=["*.json", "*.jinja", "*.safetensors"]
        )
      except Exception as e:
        raise runners.Error(f"Could not download {model}: {e}") from e
    context = settings.context_window or _CONTEXT
    return _Chat(pathlib.Path(folder), accelerator, context, weights)
