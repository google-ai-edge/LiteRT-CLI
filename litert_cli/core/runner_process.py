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

"""Runs the model of a runner in a process of its own, for `litert serve`.

A model that crashes does not take the server along, and gives its memory back
when it ends. The process is this module with the name of the model. It takes
and answers one JSON object a line.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Sequence
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from typing import Any

from litert_cli.core import runners

_BYTES = ("audio", "image")


def _encode(value: Any) -> str:
  """Returns `Inputs` or `Outputs` as a line of JSON."""
  fields = {k: v for k, v in vars(value).items() if v is not None}
  for name in _BYTES:
    if name in fields:
      fields[name] = base64.b64encode(fields[name]).decode("ascii")
  if "options" in fields:
    fields["options"] = dict(fields["options"])
  return json.dumps(fields)


def _decode(kind: type[Any], fields: dict[str, Any]) -> Any:
  for name in _BYTES:
    if name in fields:
      fields[name] = base64.b64decode(fields[name])
  return kind(**fields)


class Process:
  """A model in a process of its own. Threads can share it."""

  def __init__(self, model: str, accelerator: str | None = None):
    self._model = model
    self._argv = [sys.executable, "-m", "litert_cli.core.runner_process"]
    if accelerator:
      self._argv.append(f"--accelerator={accelerator}")
    self._argv += ["--", model]
    self._lock = threading.Lock()  # Held for a whole request.
    self._state = threading.Lock()  # For the two fields below.
    self._process: subprocess.Popen[str] | None = None
    self._closed = False

  def start(self) -> None:
    """Starts the process, if needed, and waits until the model is loaded.

    Raises:
      runners.Error: If the model cannot be loaded.
    """
    with self._lock:
      self._running()

  def _running(self) -> subprocess.Popen[str]:
    """Returns the process, with the model loaded."""
    with self._state:
      if self._closed:
        raise runners.Error("The server is stopping.")
      if self._process is not None and self._process.poll() is None:
        return self._process
      process = self._process = subprocess.Popen(
          self._argv,
          stdin=subprocess.PIPE,
          stdout=subprocess.PIPE,
          encoding="utf-8",
      )
    try:
      self._answer(process)
    except BaseException:  # Also if the user interrupts it.
      self._drop(process)
      raise
    return process

  def _answer(self, process: subprocess.Popen[str]) -> dict[str, Any]:
    """Returns the next answer; errors are raised."""
    line = process.stdout.readline()
    if not line.endswith("\n"):  # Also if it ended in the middle of a line.
      raise runners.Error(
          f"The process of {self._model} ended with exit code {process.wait()}."
      )
    try:
      answer = json.loads(line)
    except json.JSONDecodeError as e:
      raise runners.Error(f"{self._model} gave an answer that is wrong.") from e
    if "wrong" in answer:
      raise ValueError(answer["wrong"])
    if "error" in answer:
      raise runners.Error(answer["error"])
    return answer

  def run(self, inputs: runners.Inputs) -> runners.Outputs:
    """Answers one request; others wait. Loads a model that failed again.

    Args:
      inputs: The request.

    Raises:
      ValueError: If the request is wrong.
      runners.Error: If the model has failed.
    """
    with self._lock:
      process = self._running()
      request = _encode(inputs) + "\n"
      try:
        with contextlib.suppress(OSError):  # `_answer` says that it ended.
          process.stdin.write(request)
          process.stdin.flush()
        return _decode(runners.Outputs, self._answer(process))
      except ValueError:
        raise  # Only the request was wrong.
      except BaseException:
        # What the runner started may be gone, even if this process is not. Or
        # its answer is still to come, and would be taken for the next one.
        self._drop(process)
        raise

  def close(self) -> None:
    """Ends the process, also while it answers."""
    with self._state:
      self._closed = True
      process, self._process = self._process, None
    if process is not None:
      end(process)
      # A request that waits for it ends now, and needs the pipes until then.
      if self._lock.acquire(timeout=5):
        _close_pipes(process)
        self._lock.release()

  def _drop(self, process: subprocess.Popen[str]) -> None:
    """Ends a process after a failure. The next request starts a new one."""
    with self._state:
      if self._process is process:
        self._process = None
    end(process)
    _close_pipes(process)


def _close_pipes(process: subprocess.Popen[str]) -> None:
  for pipe in (process.stdin, process.stdout):
    with contextlib.suppress(OSError):
      pipe.close()


def end(process: subprocess.Popen[str]) -> None:
  """Ends a process, which gets some time to close its model."""
  if process.poll() is None:
    process.terminate()
    try:
      process.wait(timeout=8)
    except subprocess.TimeoutExpired:
      process.kill()
      process.wait()


def main(argv: Sequence[str] | None = None) -> int:
  """The process: loads a model and answers until stdin ends."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--accelerator")
  parser.add_argument("model")
  args = parser.parse_args(argv)
  # What libraries print must not get between the answers.
  answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
  os.dup2(2, 1)

  def say(line: str) -> None:
    answers.write(line + "\n")
    answers.flush()

  # So that the model is closed. Without this, Python ends at once.
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  match = runners.find(args.model)
  try:
    if match is None:
      raise runners.Error(f"No runner knows {args.model}.")
    model = match.runner.load(args.model, args.accelerator)
  except Exception as e:  # pylint: disable=broad-exception-caught
    say(json.dumps({"error": str(e) or type(e).__name__}))
    return 1
  say(json.dumps({"ready": True}))
  try:
    for line in sys.stdin:
      try:
        answer = model.run(_decode(runners.Inputs, json.loads(line)))
        if answer == runners.Outputs():
          raise runners.Error(f"The runner '{match.name}' gave no answer.")
        say(_encode(answer))
      except ValueError as e:
        say(json.dumps({"wrong": str(e)}))
      except Exception as e:  # pylint: disable=broad-exception-caught
        say(json.dumps({"error": str(e) or type(e).__name__}))
        break  # The next request gets a new process.
  finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    model.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
