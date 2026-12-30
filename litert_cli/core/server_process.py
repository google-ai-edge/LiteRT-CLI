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

"""Runs the program of a `ServerRunner` for `litert serve`."""

from __future__ import annotations

import http.client
import os
import socket
import subprocess
import threading
import time

import click
from litert_cli import runners
from litert_cli.core import runner_process

_HOST = "127.0.0.1"
_PATIENCE = 30  # Seconds until a hint what `litert serve` waits for.


def free_port() -> int:
  with socket.create_server((_HOST, 0)) as s:
    return s.getsockname()[1]


class ServerProcess:
  """A server for one model. Threads can share it."""

  def __init__(
      self,
      model: str,
      runner: runners.ServerRunner,
      settings: runners.Settings,
  ):
    self._model = model
    self._runner = runner
    self._settings = settings
    self._lock = threading.Lock()  # Held while the program starts.
    self._state = threading.Lock()  # For the fields below.
    self._process: subprocess.Popen[bytes] | None = None
    self._port = 0
    self._closed = False
    self.max_concurrent: int | None = None

  def start(self) -> int:
    """Starts the program if it does not run, and returns its port.

    Raises:
      runners.Error: If it cannot be started.
    """
    with self._lock:
      with self._state:
        if self._closed:
          raise runners.Error("The server is stopping.")
        if self._process is not None and self._process.poll() is None:
          return self._port
      port = free_port()
      server = self._runner.server(self._model, port, self._settings)
      with self._state:
        if self._closed:  # Meanwhile, as that can take long.
          raise runners.Error("The server is stopping.")
        try:
          process = subprocess.Popen(
              list(server.command),
              stdin=subprocess.DEVNULL,
              env={**os.environ, **server.env},
          )
        except OSError as e:
          raise runners.Error(
              f"Cannot start {server.command[0]}: {e.strerror}"
          ) from e
        self._process, self._port = process, port
        self.max_concurrent = server.max_concurrent
      try:
        self._wait(process, port, server)
      except BaseException:  # Also if the user interrupts it.
        runner_process.end(process)
        raise
      return port

  def _wait(
      self,
      process: subprocess.Popen[bytes],
      port: int,
      server: runners.Server,
  ) -> None:
    """Waits until the program can take requests."""
    hint = time.monotonic() + _PATIENCE
    deadline = time.monotonic() + server.ready_timeout
    while process.poll() is None:
      if time.monotonic() > deadline:
        raise runners.Error(
            f"The server for {self._model} was not ready after"
            f" {server.ready_timeout:g} s."
        )
      connection = http.client.HTTPConnection(_HOST, port, timeout=5)
      try:
        connection.request("GET", server.ready_path)
        if connection.getresponse().status < 500:
          return
      except (OSError, http.client.HTTPException):
        pass
      finally:
        connection.close()
      if time.monotonic() > hint:
        hint = float("inf")
        click.echo(
            f"Still waiting for {self._model}:"
            f" http://{_HOST}:{port}{server.ready_path} does not answer yet.",
            err=True,
        )
      time.sleep(0.1)
    raise runners.Error(
        f"The server for {self._model} ended with exit code"
        f" {process.returncode}."
    )

  def close(self) -> None:
    """Ends the program, also while it starts or answers."""
    with self._state:
      self._closed = True
      process = self._process
    if process is not None:
      runner_process.end(process)
