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

"""The server side of a WebSocket (RFC 6455) without extensions."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import socket
import struct
import sys
import threading
from typing import BinaryIO

_MAX_MESSAGE = 20 * 1024 * 1024  # OpenAI allows 15 MB of sound in an event.
_MORE, _TEXT, _CLOSE, _PING, _PONG = 0, 1, 8, 9, 10


class ProtocolError(Exception):
  """The client does not follow the protocol."""

  def __init__(self, message: str, status: int = 1002):
    super().__init__(message)
    self.status = status  # For the goodbye.


def accept_key(key: str) -> str:
  """Returns the `Sec-WebSocket-Accept` for a `Sec-WebSocket-Key`."""
  magic = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
  return base64.b64encode(hashlib.sha1(magic.encode()).digest()).decode()


class WebSocket:
  """An open connection. `send` can be called from any thread."""

  def __init__(self, connection: socket.socket, reader: BinaryIO):
    """Takes over a connection after the handshake.

    Args:
      connection: Where to write.
      reader: Reads from the connection, and may have read ahead.
    """
    self._connection = connection
    self._reader = reader
    self._lock = threading.Lock()
    self._closed = False

  def receive(self) -> str | None:
    """Returns the next text, or None at the end.

    Raises:
      ProtocolError: The connection has to be closed.
      ConnectionError: The client has left in the middle of a message.
    """
    message = bytearray()
    started = False
    while True:
      head = self._reader.read(2)
      if len(head) < 2:
        return None
      last, kind, size = head[0] & 0x80, head[0] & 0x0F, head[1] & 0x7F
      if head[0] & 0x70 or not head[1] & 0x80:
        raise ProtocolError("The frame is wrong.")
      if kind >= _CLOSE and (size > 125 or not last):
        raise ProtocolError("A control frame is short and whole.")
      if size == 126:
        size = int.from_bytes(self._read(2), "big")
      elif size == 127:
        size = int.from_bytes(self._read(8), "big")
      if size + len(message) > _MAX_MESSAGE:
        raise ProtocolError("The message is too long.", 1009)
      mask = self._read(4)
      data = _unmask(self._read(size), mask)
      if kind == _CLOSE:
        self.close()
        return None
      if kind == _PING:
        self._send(_PONG, data)
      elif kind == _MORE and started or kind == _TEXT and not started:
        started = True
        message += data
        if last:
          try:
            return message.decode("utf-8")
          except UnicodeDecodeError as e:
            raise ProtocolError("The text is not UTF-8.", 1007) from e
      elif kind != _PONG:
        raise ProtocolError("The client can only send text.", 1003)

  def send(self, text: str) -> None:
    """Sends a text. Does nothing once the connection is closed."""
    self._send(_TEXT, text.encode())

  def close(self, status: int = 1000) -> None:
    """Says goodbye, once."""
    self._send(_CLOSE, struct.pack("!H", status))

  def _read(self, size: int) -> bytes:
    data = self._reader.read(size)
    if len(data) < size:
      raise ConnectionError("The client has left.")
    return data

  def _send(self, kind: int, data: bytes) -> None:
    """Writes a frame."""
    size = len(data)
    if size < 126:
      head = bytes((0x80 | kind, size))
    elif size < 1 << 16:
      head = struct.pack("!BBH", 0x80 | kind, 126, size)
    else:
      head = struct.pack("!BBQ", 0x80 | kind, 127, size)
    with self._lock:
      if self._closed:
        return
      self._closed = kind == _CLOSE
      try:
        self._connection.sendall(head + data)
      except OSError:  # Maybe it takes nothing any more. Then end `receive`.
        self._closed = True
        with contextlib.suppress(OSError):
          self._connection.shutdown(socket.SHUT_RDWR)


def notice_silence(connection: socket.socket, seconds: int) -> None:
  """Lets a connection fail if the other side is gone.

  Args:
    connection: The connection.
    seconds: How long a write waits until the other side takes something.
  """
  connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
  # Unlike `settimeout`, this does not limit how long a read waits.
  if sys.platform == "win32":
    limit = struct.pack("L", seconds * 1000)
  else:
    limit = struct.pack("ll", seconds, 0)
  connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, limit)


def _unmask(data: bytes, mask: bytes) -> bytes:
  if not data:
    return data
  key = (mask * (len(data) // 4 + 1))[: len(data)]
  number = int.from_bytes(data, "big") ^ int.from_bytes(key, "big")
  return number.to_bytes(len(data), "big")
