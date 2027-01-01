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

"""HTTP server of `litert serve` for the models of runners.

Requests for a model of a `ServerRunner` go to its server, as they are.
Everything else goes to `litert-lm serve`, which runs behind this one, but these
routes of the OpenAI API, if they are for a model of an `EngineRunner`:

- POST /v1/chat/completions
- POST /v1/responses
- POST /v1/audio/transcriptions
- POST /v1/audio/speech
- POST /v1/images/generations
- POST /v1/embeddings
- GET /v1/realtime, as a WebSocket

GET /v1/models lists the models of all. GET /health checks liveness.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator, Mapping
import contextlib
import email.message
import hmac
import http.client
import http.server
import ipaddress
import json
import math
import re
import selectors
import socket
import struct
import threading
import time
from typing import Any
import urllib.parse

from litert_cli import runners
from litert_cli.core import chat_api
from litert_cli.core import pieces
from litert_cli.core import realtime_api
from litert_cli.core import responses_api
from litert_cli.core import runner_process
from litert_cli.core import server_process
from litert_cli.core import websocket

_ROUTES = {
    "/v1/audio/transcriptions": runners.AUDIO_TRANSCRIPTIONS,
    "/v1/audio/speech": runners.AUDIO_SPEECH,
    "/v1/images/generations": runners.IMAGES_GENERATIONS,
    "/v1/embeddings": runners.EMBEDDINGS,
}
_MAX_BODY = 200 * 1024 * 1024
_MAX_LINE = 65536
_MAX_IMAGES = 4
_SEND_SECONDS = 30  # A client that takes nothing for so long has left.
_KEY_OFFER = "openai-insecure-api-key."  # As browsers do it with OpenAI.
# `litert-lm serve` answers one request at a time and lets 5 wait. macOS refuses
# more, so they wait here.
_MAX_CHATS = 4
_MAX_IDLE_PER_PORT = 8
_PCM_RATE = 24000  # What clients of OpenAI expect without a file header.
# Headers that belong to one connection only.
_HOP_HEADERS = frozenset(
    ("connection", "expect", "host", "keep-alive", "transfer-encoding")
)


def _parse_form(content_type: str, body: bytes) -> dict[str, bytes]:
  """Returns the fields of a multipart/form-data body."""
  header = email.message.Message()
  header["content-type"] = content_type
  boundary = header.get_param("boundary")
  if header.get_content_type() != "multipart/form-data" or not boundary:
    raise ValueError("Send the sound file as multipart/form-data.")
  fields = {}
  for part in (b"\r\n" + body).split(b"\r\n--" + str(boundary).encode())[1:]:
    head, separator, data = part.partition(b"\r\n\r\n")
    if not separator:
      continue
    about = email.message_from_bytes(head.strip() + b"\r\n\r\n")
    name = about.get_param("name", header="content-disposition")
    if name:
      fields[str(name)] = data
  return fields


def _take(request: dict[str, Any], name: str, *allowed: Any) -> Any:
  """Takes a field out that is missing or has one of the allowed values."""
  value = request.pop(name, None)
  if value is not None and (value not in allowed or isinstance(value, bool)):
    raise ValueError(
        f"{name} can only be {' or '.join(map(str, allowed))}, not {value!r}."
    )
  return value


def _is_local(host: str | None) -> bool:
  """Returns whether a host name can only be this machine."""
  if not host:
    return False
  host = host.lower()
  if host == "localhost" or host.endswith(".localhost"):
    return True
  try:
    return ipaddress.ip_address(host).is_loopback
  except ValueError:
    return False


def _host_of(url: str) -> str | None:
  """Returns the host name if the URL has nothing else but a port."""
  try:
    parts = urllib.parse.urlsplit(url)
    parts.port  # Raises if it is wrong.  # pylint: disable=pointless-statement
  except ValueError:
    return None
  if "@" in parts.netloc or parts.path or parts.query or parts.fragment:
    return None
  return parts.hostname


def _reads(connection: socket.socket) -> selectors.BaseSelector:
  """Returns what waits until a connection has data, for `with`.

  `select.select` cannot do that if many files are open.
  """
  selector = selectors.DefaultSelector()
  selector.register(connection, selectors.EVENT_READ)
  return selector


class _ConnectionPool:
  """Bounded per-port pool of idle loopback HTTP/1.1 connections."""

  def __init__(self, max_idle_per_port: int = _MAX_IDLE_PER_PORT):
    self._max = max_idle_per_port
    self._lock = threading.Lock()
    self._idle: dict[int, list[http.client.HTTPConnection]] = {}
    self._closed = False

  def acquire(self, port: int) -> tuple[http.client.HTTPConnection, bool]:
    """Returns `(connection, reused)` for `127.0.0.1:port`."""
    with self._lock:
      bucket = self._idle.get(port)
      while bucket:
        conn = bucket.pop()
        if conn.sock is None:
          conn.close()
          continue
        try:
          with _reads(conn.sock) as data:
            # An idle HTTP/1.1 socket must not have EOF or unsolicited bytes.
            if data.select(0):
              conn.close()
              continue
        except (OSError, ValueError):
          conn.close()
          continue
        return conn, True
    return http.client.HTTPConnection("127.0.0.1", port), False

  def release(self, port: int, conn: http.client.HTTPConnection) -> None:
    """Returns a clean connection to the pool, or closes it."""
    if conn.sock is None:
      conn.close()
      return
    with self._lock:
      if not self._closed:
        bucket = self._idle.setdefault(port, [])
        if len(bucket) < self._max:
          bucket.append(conn)
          return
    conn.close()

  def close(self) -> None:
    """Closes every idle connection."""
    with self._lock:
      self._closed = True
      buckets = list(self._idle.values())
      self._idle.clear()
    for bucket in buckets:
      for conn in bucket:
        with contextlib.suppress(OSError):
          conn.close()


class _ClientLeft(Exception):
  """The client does not wait for the answer any more."""


class _Handler(http.server.BaseHTTPRequestHandler):
  """Answers one connection."""

  protocol_version = "HTTP/1.1"
  server: Server

  def _send_cors(self) -> None:
    origins = self.headers.get_all("Origin") or []
    if len(origins) == 1:
      origin = origins[0]
      if not any(ord(c) <= 0x20 or ord(c) == 0x7F for c in origin) and (
          _is_local(_host_of(origin))
      ):
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")

  def _send(self, status: int, content_type: str, body: bytes) -> None:
    self.send_response(status)
    self._send_cors()
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def _send_json(self, value: Any, status: int = 200) -> None:
    self._send(status, "application/json", json.dumps(value).encode())

  def _fail(
      self,
      status: int,
      message: str,
      *,
      code: str | None = None,
      param: str | None = None,
  ) -> None:
    kind = "invalid_request_error" if status < 500 else "server_error"
    self._send_json(
        {
            "error": {
                "message": message,
                "type": kind,
                "param": param,
                "code": code,
            }
        },
        status,
    )

  def _handle(self) -> None:
    """Answers one request."""
    try:
      self._route()
    except (_ClientLeft, ConnectionError):
      self.close_connection = True

  def _check_auth(self) -> bool:
    """Verifies the optional API key in constant time, sending 401 on failure."""
    expected = self.server.api_key
    if not expected:
      return True
    provided = ""
    auth = self.headers.get("Authorization") or ""
    if auth:
      scheme, _, token = auth.partition(" ")
      if scheme.lower() == "bearer":
        provided = token.strip()
    if not provided:
      provided = (self.headers.get("X-API-Key") or "").strip()
    if not provided:  # A browser cannot send the others with a WebSocket.
      for offer in self._subprotocols():
        if offer.startswith(_KEY_OFFER):
          provided = offer.removeprefix(_KEY_OFFER)
    if provided and hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
      return True
    self.close_connection = True  # Avoid reading an unauthenticated body.
    self.send_response(401)
    self._send_cors()
    self.send_header("Connection", "close")
    self.send_header("WWW-Authenticate", "Bearer")
    payload = json.dumps({
        "error": {
            "message": "Invalid or missing API key.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    }).encode()
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(payload)))
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(payload)
    return False

  def _route(self) -> None:
    path = self.path.partition("?")[0]
    is_health = path == "/health" and self.command in ("GET", "HEAD")
    if self.command != "OPTIONS" and not is_health and not self._check_auth():
      return
    body = self._body()
    if body is None:
      self.close_connection = True  # The rest of the request is not read.
      return
    if self.command == "OPTIONS":
      self.send_response(204)
      self._send_cors()
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
      self.send_header(
          "Access-Control-Allow-Headers",
          "Authorization, Content-Type, X-API-Key",
      )
      self.send_header("Content-Length", "0")
      self.end_headers()
      return
    if is_health:
      self._send_json({"status": "ok"})
      return
    if path == "/v1/realtime" and self.command == "GET":
      self._converse()
      return
    server_name = self._model(body) if self.server.servers else None
    if server_name and (server := self.server.servers.get(server_name)):
      places = self.server.places_for(
          server_name, getattr(server, "max_concurrent", None)
      )
      port = 0
      if places is None:
        try:
          port = server.start()  # Populates max_concurrent on first start.
        except runners.Error as e:
          self._fail(500, str(e))
          return
        places = self.server.places_for(
            server_name, getattr(server, "max_concurrent", None)
        )
      with self._acquire_place(places):
        if places is not None:
          try:
            port = server.start()  # Refresh if it crashed while waiting.
          except runners.Error as e:
            self._fail(500, str(e))
            return
        self._forward(body, port)
    elif (
        path in ("/v1/chat/completions", "/v1/responses")
        and self.command == "POST"
        and (model := self._chat_model(body))
    ):
      try:
        if path == "/v1/responses":
          self._responses(model, json.loads(body))
        else:
          self._chat(model, json.loads(body))
      except ValueError as e:
        self._fail(400, str(e))
      except runners.Error as e:
        self._fail(500, str(e))
    elif (
        path in ("/v1/chat/completions", "/v1/responses")
        and self.command == "POST"
        and not self.server.chat_port
    ):
      self._reject_chat(body, path)
    elif path in _ROUTES:
      if self.command == "POST":
        self._answer(path, body)
      else:
        self._fail(405, "Use POST.")
    elif path == "/v1/models" and self.command in ("GET", "HEAD"):
      self._list_models()
    elif path.startswith("/v1/models/") and self.command in ("GET", "HEAD"):
      model_id = urllib.parse.unquote(path.removeprefix("/v1/models/"))
      self._retrieve_model(model_id)
    elif self.server.chat_port:
      self._forward_chat(body)
    else:
      name = self._model(body)
      what = f"No model {name!r}" if name else "There is no chat model"
      self._fail(404, f"{what} on this server for {path}.")

  def _model(self, body: bytes) -> str | None:
    """Returns the model that a request names, if any."""
    kind = self.headers.get("Content-Type") or ""
    try:
      if self.headers.get_content_type() == "multipart/form-data":
        return _parse_form(kind, body).get("model", b"").decode("utf-8")
      model = json.loads(body)["model"]
      return model if isinstance(model, str) else None
    except (KeyError, TypeError, ValueError):
      return None

  def _body(self) -> bytes | None:
    """Returns the body of a request, or None after refusing the request."""
    # No key is checked, so keep out the web pages that a browser shows: those
    # of other sites, and those that use a name of their own for this machine.
    origins = self.headers.get_all("Origin") or []
    if len(origins) > 1 or not all(_is_local(_host_of(o)) for o in origins):
      self._fail(403, "Web pages of other sites cannot use this server.")
      return None
    hosts = self.headers.get_all("Host") or []
    if self.server.is_local and (
        len(hosts) > 1 or not all(_is_local(_host_of(f"//{h}")) for h in hosts)
    ):
      self._fail(403, f"This server is not {', '.join(hosts)}.")
      return None
    sizes = self.headers.get_all("Content-Length")
    if codings := self.headers.get_all("Transfer-Encoding"):
      if (
          sizes
          or [c.strip(" \t").lower() for c in codings] != ["chunked"]
          or self.request_version == "HTTP/1.0"
      ):
        self._fail(400, "Transfer-Encoding is wrong.")
        return None
      return self._read_chunks()
    sizes = sizes or ["0"]
    if len(sizes) > 1 or not re.fullmatch("[0-9]{1,18}", sizes[0]):
      self._fail(400, "Content-Length is wrong.")
      return None
    size = int(sizes[0])
    if size > _MAX_BODY:
      self._fail(413, "The request is too large.")
      return None
    body = self.rfile.read(size)
    if len(body) < size:
      self._fail(400, "The request is not complete.")
      return None
    return body

  def _read_chunks(self) -> bytes | None:
    """Returns a body that comes in chunks, or None after refusing it."""
    body = bytearray()
    while True:
      # The size in hex, and maybe an extension, which means nothing here.
      head = re.fullmatch(
          rb"([0-9A-Fa-f]{1,16})[ \t]*(?:;[^\r\n]*)?\r\n",
          self.rfile.readline(_MAX_LINE),
      )
      if not head:
        self._fail(400, "The request is not complete.")
        return None
      size = int(head[1], 16)
      if not size:
        break
      if len(body) + size > _MAX_BODY:
        self._fail(413, "The request is too large.")
        return None
      body += self.rfile.read(size)
      if self.rfile.read(2) != b"\r\n":
        self._fail(400, "The request is not complete.")
        return None
    for _ in range(100):  # More headers can follow, which mean nothing here.
      line = self.rfile.readline(_MAX_LINE)
      if line == b"\r\n":
        return bytes(body)
      if not line.endswith(b"\r\n"):
        break
    self._fail(400, "The request is not complete.")
    return None

  def _chat_model(self, body: bytes) -> Media | None:
    """Returns the model of a runner that a chat is for, if it is for one."""
    if self.headers.get_content_type() != "application/json":
      return None
    try:
      model = self.server.media.get(json.loads(body)["model"])
    except (KeyError, TypeError, ValueError):
      return None
    if model and runners.CHAT_COMPLETIONS in model.info.apis:
      return model
    return None

  def _converse(self) -> None:
    """Has a conversation by voice over a WebSocket."""
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
    name = query.get("model", [""])[0]
    model = self.server.media.get(name)
    fields = model.info.apis.get(runners.CHAT_COMPLETIONS, ()) if model else ()
    if not model or not {"input_audio", "modalities", "audio"} <= set(fields):
      self._fail(404, f"No model {name!r} on this server hears and speaks.")
      return
    key = self.headers.get("Sec-WebSocket-Key")
    if (
        (self.headers.get("Upgrade") or "").lower() != "websocket"
        or self.headers.get("Sec-WebSocket-Version") != "13"
        or not key
    ):
      self._fail(426, "Connect with a WebSocket of version 13.")
      return
    self.close_connection = True
    self.send_response(101)
    self.send_header("Upgrade", "websocket")
    self.send_header("Connection", "Upgrade")
    self.send_header("Sec-WebSocket-Accept", websocket.accept_key(key))
    if "realtime" in self._subprotocols():  # Or browsers hang up.
      self.send_header("Sec-WebSocket-Protocol", "realtime")
    self.end_headers()
    websocket.notice_silence(self.connection, _SEND_SECONDS)
    client = websocket.WebSocket(self.connection, self.rfile)

    def transcriber(wanted: str) -> realtime_api.Ask | None:
      all_media = self.server.media
      for media in (all_media.get(wanted), model, *all_media.values()):
        if media and runners.AUDIO_TRANSCRIPTIONS in media.info.apis:
          return media.ask
      return None

    session = realtime_api.Session(
        name,
        model.ask,
        transcriber,
        lambda event: client.send(json.dumps(event)),
    )
    threading.Thread(target=session.run, daemon=True).start()
    try:
      while (text := client.receive()) is not None:
        try:
          session.receive(json.loads(text))
        except (ValueError, RecursionError) as e:
          error = {"type": "invalid_request_error", "message": str(e)}
          client.send(json.dumps({"type": "error", "error": error}))
    except websocket.ProtocolError as e:
      client.close(e.status)
    finally:
      session.close()

  def _subprotocols(self) -> list[str]:
    offers = ",".join(self.headers.get_all("Sec-WebSocket-Protocol") or [])
    return [offer.strip() for offer in offers.split(",")]

  def _check_client(self) -> None:
    """Raises an error if the client has left."""
    with _reads(self.connection) as data:
      readable = data.select(0)
    try:
      left = readable and not self.connection.recv(1, socket.MSG_PEEK)
    except ConnectionError as e:
      raise _ClientLeft from e
    if left:
      raise _ClientLeft

  def _ask(
      self, model: Media, api: str, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    """Yields the pieces of an answer. The model stops if the client leaves."""
    with contextlib.closing(model.ask(api, request)) as answer:
      for piece in answer:
        self._check_client()
        yield piece

  def _send_sse(self, frames: Iterator[bytes]) -> None:
    """Writes pre-formatted SSE frames using chunked HTTP/1.1 or HTTP/1.0."""
    first = next(frames, None)  # A wrong request fails before headers are sent.
    chunked = self.request_version != "HTTP/1.0"  # Which has no chunks.
    self.send_response(200)
    self._send_cors()
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    if chunked:
      self.send_header("Transfer-Encoding", "chunked")
    else:
      self.close_connection = True  # This is where the answer ends.
      self.send_header("Connection", "close")
    self.end_headers()
    try:
      frame = first
      while frame is not None:
        self.wfile.write(
            b"%x\r\n%s\r\n" % (len(frame), frame) if chunked else frame
        )
        self.wfile.flush()
        frame = next(frames, None)
      if chunked:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
    except Exception:
      self.close_connection = True
      raise

  def _chat(self, model: Media, fields: Mapping[str, Any]) -> None:
    """Answers a chat, at once or in pieces."""
    api = runners.CHAT_COMPLETIONS
    known = model.info.apis[api]
    request = chat_api.request(fields, known)
    stops = () if "stop" in known else tuple(request.pop("stop", ()))
    with contextlib.closing(self._ask(model, api, request)) as raw_answer:
      answer = chat_api.apply_stop(raw_answer, stops) if stops else raw_answer
      with contextlib.closing(answer):
        if not fields.get("stream"):
          self._send_json(chat_api.answer(fields, list(answer)))
          return
        self._send_sse(
            f"data: {ev}\n\n".encode() for ev in chat_api.events(fields, answer)
        )

  def _responses(self, model: Media, fields: Mapping[str, Any]) -> None:
    """Answers an OpenAI `/v1/responses` request via `chat_completions`."""
    chat_fields = responses_api.to_chat_fields(fields)
    api = runners.CHAT_COMPLETIONS
    known = model.info.apis[api]
    request = chat_api.request(chat_fields, known)
    stops = () if "stop" in known else tuple(request.pop("stop", ()))
    model_name = str(fields["model"])
    with contextlib.closing(self._ask(model, api, request)) as raw_answer:
      answer = chat_api.apply_stop(raw_answer, stops) if stops else raw_answer
      with contextlib.closing(answer):
        if not fields.get("stream"):
          chat_resp = chat_api.answer(chat_fields, list(answer))
          self._send_json(responses_api.answer(model_name, chat_resp))
          return
        self._send_sse(
            f"event: {kind}\ndata: {data}\n\n".encode()
            for kind, data in responses_api.events(model_name, answer)
        )

  do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = _handle

  def _answer(self, path: str, body: bytes) -> None:
    """Answers a request for a speech or image model."""
    kind = self.headers.get("Content-Type") or ""
    api = _ROUTES[path]
    try:
      if api == runners.AUDIO_TRANSCRIPTIONS:
        form = _parse_form(kind, body)
        sound = form.pop("file", None)
        request = {k: v.decode("utf-8") for k, v in form.items()}
        request["file"] = sound
      else:
        if self.headers.get_content_type() != "application/json":
          raise ValueError("Send JSON with Content-Type: application/json.")
        request = json.loads(body)
        if not isinstance(request, dict):
          raise ValueError("The body is not a JSON object.")
      name = request.pop("model", None)
      if not name:
        raise ValueError("model is missing.")
      model = self.server.media.get(name) if isinstance(name, str) else None
      if model is None or api not in model.info.apis:
        if (
            model is None
            and api == runners.EMBEDDINGS
            and self.server.chat_port
        ):
          self._forward_chat(body)
          return
        self._fail(404, f"No model {name!r} on this server for {path}.")
        return
      request.pop("user", None)  # Who asks makes no difference.
      request = {k: v for k, v in request.items() if v is not None}
      needed = request.get(runners.APIS[api])
      if not needed or isinstance(needed, str) and not needed.strip():
        raise ValueError(f"{runners.APIS[api]} is missing.")
      if api not in (
          runners.AUDIO_TRANSCRIPTIONS,
          runners.EMBEDDINGS,
      ) and not isinstance(needed, str):
        raise ValueError(f"{runners.APIS[api]} must be text.")
      if api == runners.AUDIO_TRANSCRIPTIONS:
        self._transcribe(model, request)
      elif api == runners.AUDIO_SPEECH:
        self._speak(model, request)
      elif api == runners.EMBEDDINGS:
        self._embed(model, name, request)
      else:
        self._draw(model, request)
    except ValueError as e:  # Also wrong JSON and text that is not UTF-8.
      self._fail(400, str(e))
    except runners.Error as e:
      self._fail(500, str(e))

  def _embed(self, model: Media, name: str, request: dict[str, Any]) -> None:
    raw = request["input"]
    if isinstance(raw, str):
      texts = [raw]
    elif isinstance(raw, list) and all(
        isinstance(x, str) and x.strip() for x in raw
    ):
      texts = raw
    else:
      raise ValueError("input must be text or a list of non-empty texts.")
    encoding = _take(request, "encoding_format", "float", "base64") or "float"
    dims = request.get("dimensions")
    if dims is not None and (
        isinstance(dims, bool) or not isinstance(dims, int) or dims < 1
    ):
      raise ValueError("dimensions must be a positive integer.")
    request["input"] = texts
    vectors, tokens = pieces.embeddings(
        self._ask(model, runners.EMBEDDINGS, request)
    )
    if len(vectors) != len(texts):
      raise runners.Error(
          f"Expected {len(texts)} embedding(s), got {len(vectors)}."
      )
    data = []
    for index, vec in enumerate(vectors):
      if dims is not None and len(vec) != dims:
        raise runners.Error(
            f"Expected embedding of length {dims}, got {len(vec)}."
        )
      if not all(math.isfinite(x) for x in vec):
        raise runners.Error("Embedding contains non-finite values.")
      value: Any = vec
      if encoding == "base64":
        try:
          packed = struct.pack(f"<{len(vec)}f", *vec)
        except OverflowError as e:
          raise runners.Error("Embedding value overflows float32.") from e
        value = base64.b64encode(packed).decode("ascii")
      data.append({"object": "embedding", "index": index, "embedding": value})
    self._send_json({
        "object": "list",
        "data": data,
        "model": name,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    })

  def _transcribe(self, model: Media, request: dict[str, Any]) -> None:
    form = _take(request, "response_format", "json", "text")
    _take(request, "stream", "false")
    text = pieces.text(
        self._ask(model, runners.AUDIO_TRANSCRIPTIONS, request)
    )
    if form == "text":
      self._send(200, "text/plain; charset=utf-8", f"{text}\n".encode())
    else:
      self._send_json({"text": text})

  def _speak(self, model: Media, request: dict[str, Any]) -> None:
    form = _take(request, "response_format", "wav", "pcm")
    _take(request, "stream_format", "audio")
    known = model.info.apis[runners.AUDIO_SPEECH]
    if "speed" not in known:
      _take(request, "speed", 1)
    if "voice" not in known:  # OpenAI needs it, also if there is only one.
      request.pop("voice", None)
    answer = self._ask(model, runners.AUDIO_SPEECH, request)
    if form == "pcm":
      self._send_pcm(answer)
    else:
      self._send(200, "audio/wav", pieces.wav(answer))

  def _send_pcm(self, answer: Iterator[Mapping[str, Any]]) -> None:
    """Sends speech while it is made."""
    with contextlib.closing(answer):
      sounds = (p for p in answer if p.get("audio"))
      piece = next(sounds, None)  # A wrong request fails here.
      if piece is None:
        raise runners.Error("The model gave no audio.")
      rate = piece["sample_rate"]
      if rate != _PCM_RATE:
        raise ValueError(
            f"pcm has {_PCM_RATE} samples a second, but this model has {rate}."
            " Use wav."
        )
      try:
        self.send_response(200)
        self._send_cors()
        self.send_header("Content-Type", "audio/pcm")
        chunked = self.request_version != "HTTP/1.0"  # Which has no chunks.
        if chunked:
          self.send_header("Transfer-Encoding", "chunked")
        else:
          self.close_connection = True  # This is where the sound ends.
        self.end_headers()
        while piece is not None:
          data = piece["audio"]
          self.wfile.write(
              b"%x\r\n%s\r\n" % (len(data), data) if chunked else data
          )
          piece = next(sounds, None)
        if chunked:
          self.wfile.write(b"0\r\n\r\n")
      except (ValueError, runners.Error):
        self.close_connection = True  # Without the last line it is not whole.

  def _draw(self, model: Media, request: dict[str, Any]) -> None:
    """Answers with one or more pictures."""
    _take(request, "response_format", "b64_json")
    _take(request, "output_format", "png")
    count = request.pop("n", 1)
    if type(count) is not int or not 1 <= count <= _MAX_IMAGES:
      raise ValueError(f"n must be a number from 1 to {_MAX_IMAGES}.")
    request = {
        k: v for k, v in request.items() if v != "auto" or k == "prompt"
    }
    seed = request.get("seed", 0)
    if type(seed) is not int:
      raise ValueError("seed must be a whole number.")
    images = []
    for i in range(count):
      if i and "seed" in model.info.apis[runners.IMAGES_GENERATIONS]:
        # Without another seed, the pictures would be the same.
        request = {**request, "seed": (seed + i) % 2**31}
      image = pieces.png(
          self._ask(model, runners.IMAGES_GENERATIONS, request)
      )
      images.append({"b64_json": base64.b64encode(image).decode("ascii")})
    self._send_json({"created": int(time.time()), "data": images})

  def _reject_chat(
      self, body: bytes, path: str = "/v1/chat/completions"
  ) -> None:
    """Returns 400 for malformed/missing-model chat requests, else 404."""
    if self.headers.get_content_type() != "application/json":
      self._fail(400, "Send JSON with Content-Type: application/json.")
      return
    try:
      payload = json.loads(body)
    except ValueError as e:
      self._fail(400, f"Malformed JSON body: {e}")
      return
    if not isinstance(payload, dict):
      self._fail(400, "The body is not a JSON object.")
      return
    name = payload.get("model")
    if not isinstance(name, str) or not name.strip():
      self._fail(400, "model is missing.", param="model")
      return
    self._fail(
        404,
        f"No model {name!r} on this server for {path}.",
        code="model_not_found",
        param="model",
    )

  def _all_models(self) -> list[dict[str, Any]] | None:
    """Returns the models of all servers, or None after sending 502."""
    models: list[dict[str, Any]] = []
    if self.server.chat_port:
      port = self.server.chat_port
      with self._chat_place():
        connection, reused = self.server.pool.acquire(port)
        keep = False
        try:
          for _ in range(2):
            try:
              connection.request("GET", "/v1/models")
              resp = connection.getresponse()
              models = json.loads(resp.read())["data"]
              keep = not resp.will_close
              break
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                ConnectionError,
            ):
              if not reused:
                raise
              connection.close()
              connection = http.client.HTTPConnection("127.0.0.1", port)
              reused = False
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
          self._fail(502, f"The chat server does not answer: {e}")
          return None
        finally:
          if keep:
            self.server.pool.release(port, connection)
          else:
            connection.close()
    models += [
        {"id": name, "object": "model", "created": 0, "owned_by": "litert"}
        for name in (*self.server.media, *self.server.servers)
    ]
    return models

  def _list_models(self) -> None:
    """Lists the models of all servers."""
    models = self._all_models()
    if models is not None:
      self._send_json({"object": "list", "data": models})

  def _retrieve_model(self, model_id: str) -> None:
    """Returns one model by id, or 404 if not served here."""
    models = self._all_models()
    if models is None:
      return
    for model in models:
      if model.get("id") == model_id:
        self._send_json(model)
        return
    self._fail(
        404,
        f"No model {model_id!r} on this server.",
        code="model_not_found",
    )

  @contextlib.contextmanager
  def _acquire_place(
      self, places: threading.Semaphore | None
  ) -> Iterator[None]:
    """Waits for a concurrency slot, stopping if the client leaves."""
    if places is None:
      yield
      return
    waits = not places.acquire(blocking=False)
    while waits and not places.acquire(timeout=0.2):
      self._check_client()
    try:
      if waits:  # It may have left just before.
        self._check_client()
      yield
    finally:
      places.release()

  @contextlib.contextmanager
  def _chat_place(self) -> Iterator[None]:
    """Waits for a place at `litert-lm serve`, as long as the client does."""
    with self._acquire_place(self.server.chat_places):
      yield

  def _forward_chat(self, body: bytes) -> None:
    """Hands a request to `litert-lm serve`."""
    with self._chat_place():
      self._forward(body, self.server.chat_port)

  def _forward(self, body: bytes, port: int) -> None:
    """Hands a request to another server and its answer back as it comes."""
    headers = {
        k: v
        for k, v in self.headers.items()
        if k.lower() not in _HOP_HEADERS and k.lower() != "content-length"
    }
    connection, reused = self.server.pool.acquire(port)
    keep = False
    try:
      try:
        for _ in range(2):
          try:
            connection.request(self.command, self.path, body or None, headers)
            # Before a whole answer nothing comes for a long time. If the client
            # leaves then, closing the connection lets the server know.
            with _reads(connection.sock) as data:
              while not data.select(0.2):
                self._check_client()
            answer = connection.getresponse()
            break
          except (
              http.client.RemoteDisconnected,
              http.client.BadStatusLine,
              ConnectionError,
          ):
            if not reused or self.command not in ("GET", "HEAD"):
              raise
            connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", port)
            reused = False
      except (OSError, http.client.HTTPException) as e:
        self._fail(502, f"The chat server does not answer: {e}")
        return
      self.send_response_only(answer.status, answer.reason)
      for name, value in answer.getheaders():
        if name.lower() not in _HOP_HEADERS and (
            name.lower() != "access-control-allow-origin"
        ):
          self.send_header(name, value)
      self._send_cors()
      if answer.getheader("Content-Length") is None:
        self.send_header("Connection", "close")  # Marks the end.
        self.close_connection = True
      self.end_headers()
      try:
        while piece := answer.read1(65536):
          self.wfile.write(piece)
          self.wfile.flush()
        if answer.length:  # The chat server has ended in the middle.
          self.close_connection = True
        else:
          keep = not answer.will_close
          if keep:
            answer.close()
      except (OSError, http.client.HTTPException):
        self.close_connection = True  # One of the two is gone.
    finally:
      if keep:
        self.server.pool.release(port, connection)
      else:
        connection.close()  # The chat server stops if the client has left.


class Media:
  """A model of an `EngineRunner`."""

  def __init__(self, info: runners.ModelInfo, process: runner_process.Process):
    self.info = info
    self._process = process

  def ask(
      self, api: str, request: Mapping[str, Any]
  ) -> Iterator[Mapping[str, Any]]:
    """Returns the pieces of an answer, after checking the request."""
    runners.check(self.info, api, request)
    return self._process.ask(api, request)


class Server(http.server.ThreadingHTTPServer):
  """The server. Listens once it is made."""

  daemon_threads = True
  request_queue_size = 128  # Connections that wait to be accepted.

  def __init__(
      self,
      host: str,
      port: int,
      media: Mapping[str, Media],
      chat_port: int | None,
      servers: Mapping[str, server_process.ServerProcess] | None = None,
      api_key: str | None = None,
  ):
    """Makes a server.

    Args:
      host: Address to listen on.
      port: Port to listen on.
      media: The models of an `EngineRunner` by name.
      chat_port: Port of `litert-lm serve` on this machine, if it runs. Can be
        set later.
      servers: The servers of runners by the names of their models.
    """
    self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
    self.media = media
    self.chat_port = chat_port
    self.chat_places = threading.Semaphore(_MAX_CHATS)
    self._places_lock = threading.Lock()
    self._server_places: dict[str, tuple[int, threading.Semaphore]] = {}
    self.servers = servers or {}
    self.api_key = (api_key.strip() or None) if api_key else None
    self.is_local = _is_local(host)
    self.pool = _ConnectionPool()
    super().__init__((host, port), _Handler)

  def server_close(self) -> None:
    self.pool.close()
    super().server_close()

  def places_for(
      self, name: str, limit: int | None
  ) -> threading.Semaphore | None:
    """Returns the concurrency semaphore for a `ServerRunner`, if limited."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
      return None
    with self._places_lock:
      entry = self._server_places.get(name)
      if entry is None or entry[0] != limit:
        entry = (limit, threading.Semaphore(limit))
        self._server_places[name] = entry
      return entry[1]
