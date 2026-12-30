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

"""Runs an `Engine` in a process of its own, for `litert serve`.

A model that crashes does not take the server along, and gives its memory back
when it ends. The process is this module with the name of the model. It takes a
request as one line of JSON and answers with a line for each piece, then with
`{"done": true}`. The line `cancel` ends a request early.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import traceback
from typing import Any

from litert_cli import runners

_CANCEL_SECONDS = 10  # Longer than most engines need for a piece.


def _pack(fields: Mapping[str, Any]) -> dict[str, Any]:
  """Returns the fields of a request or a piece in a form for JSON."""
  binary = {k: v for k, v in fields.items() if isinstance(v, bytes)}
  return {
      "json": {k: v for k, v in fields.items() if k not in binary},
      "base64": {
          k: base64.b64encode(v).decode("ascii") for k, v in binary.items()
      },
  }


def _unpack(packed: Mapping[str, Any]) -> dict[str, Any]:
  binary = {k: base64.b64decode(v) for k, v in packed["base64"].items()}
  return {**packed["json"], **binary}


class Process:
  """An engine in a process of its own. Threads can share it."""

  def __init__(self, model: str, settings: runners.Settings):
    self._model = model
    self._argv = [
        sys.executable,
        "-m",
        "litert_cli.core.runner_process",
        f"--settings={json.dumps(vars(settings), default=dict)}",
        "--",
        model,
    ]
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

  def ask(
      self, api: str, request: Mapping[str, Any]
  ) -> Iterator[dict[str, Any]]:
    """Answers one request; others wait. Loads a model that failed again.

    Args:
      api: The method of `Engine` to ask.
      request: What it gets.

    Yields:
      The pieces. Closing the iterator ends the request.

    Raises:
      ValueError: If the request is wrong.
      runners.Error: If the model has failed.
    """
    line = json.dumps({"api": api, "request": _pack(request)})
    with self._lock:
      process = self._running()
      try:
        _write(process, line)
        while "done" not in (answer := self._answer(process)):
          try:
            yield _unpack(answer["piece"])
          except GeneratorExit:  # Nobody wants the rest.
            self._cancel(process)
            raise
      except (ValueError, GeneratorExit):
        raise  # The model is ready for the next request.
      except BaseException:
        # What the engine started may be gone, even if this process is not. Or
        # its answer is still to come, and would be taken for the next one.
        self._drop(process)
        raise

  def _cancel(self, process: subprocess.Popen[str]) -> None:
    """Ends the request that runs, or the process if that takes too long."""
    _write(process, "cancel")
    # The engine only stops between two pieces, and may never give the next one.
    timer = threading.Timer(_CANCEL_SECONDS, end, [process])
    timer.start()
    try:
      while "done" not in self._answer(process):
        pass
    except ValueError:
      pass
    except runners.Error:
      self._drop(process)
    finally:
      timer.cancel()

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


def _write(process: subprocess.Popen[str], line: str) -> None:
  # If the process has ended, reading its answer says so.
  with contextlib.suppress(OSError, ValueError):
    process.stdin.write(line + "\n")
    process.stdin.flush()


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


def _describe(error: Exception) -> str:
  """Returns the text for the user. Shows the author where a bug is."""
  if isinstance(error, runners.Error):
    return str(error)
  traceback.print_exception(error)
  return f"{type(error).__name__}: {error}"


def _requests() -> Iterator[tuple[dict[str, Any], threading.Event]]:
  """Yields the requests of stdin, each with an event that is set to end it."""
  waiting = queue.SimpleQueue()

  def read() -> None:
    cancelled = threading.Event()
    for line in sys.stdin:
      if line.strip() == "cancel":
        cancelled.set()  # The request that was read last.
        continue
      cancelled = threading.Event()
      waiting.put((json.loads(line), cancelled))
    cancelled.set()
    waiting.put(None)

  threading.Thread(target=read, daemon=True).start()
  while (request := waiting.get()) is not None:
    yield request


def main(argv: Sequence[str] | None = None) -> int:
  """The process: loads a model and answers until stdin ends."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--settings", type=json.loads, default={})
  parser.add_argument("model")
  args = parser.parse_args(argv)
  # What libraries print must not get between the answers.
  answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
  os.dup2(2, 1)

  def say(**answer: Any) -> None:
    answers.write(json.dumps(answer) + "\n")
    answers.flush()

  # So that the model is closed. Without this, Python ends at once.
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  match = runners.find(args.model)
  try:
    if match is None:
      raise runners.Error(f"No runner knows {args.model}.")
    engine = runners.load(
        match, args.model, runners.Settings(**args.settings)
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    say(error=_describe(e))
    return 1
  try:
    say(ready=True)
    for ask, cancelled in _requests():
      try:
        pieces = runners.ask(engine, ask["api"], _unpack(ask["request"]))
        with contextlib.closing(pieces):
          for piece in pieces:
            say(piece=_pack(piece))
            if cancelled.is_set():
              break
        say(done=True)
      except ValueError as e:
        say(wrong=str(e))
      except Exception as e:  # pylint: disable=broad-exception-caught
        say(error=_describe(e))
        break  # The next request gets a new process.
  finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    engine.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
