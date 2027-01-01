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

import base64
import http.client
import http.server
import io
import json
import os
import resource
import socket
import struct
import threading
import time
from unittest import mock
import wave

from absl.testing import absltest
from litert_cli import runners
from litert_cli.core import media_server


class _Chat(http.server.BaseHTTPRequestHandler):
  """In place of `litert-lm serve`."""

  protocol_version = "HTTP/1.1"

  def log_message(self, *args):
    pass

  def do_GET(self):
    self._send(json.dumps({"object": "list", "data": [{"id": "chat"}]}))

  def do_POST(self):
    body = self.rfile.read(int(self.headers["Content-Length"])).decode()
    if body == "cut":
      self.send_response(200)
      self.send_header("Content-Length", "100")
      self.end_headers()
      self.wfile.write(b"part")
      self.close_connection = True
      return
    if body == "wait":
      with self.server.lock:
        self.server.now += 1
        self.server.most = max(self.server.most, self.server.now)
        if self.server.now == 4:
          self.server.full.set()
      self.server.go_on.wait(10)
      with self.server.lock:
        self.server.now -= 1
      self._send("")
      return
    if body == "slow":
      if not self.connection.recv(1):  # Waits until the other side leaves.
        self.server.go_on.set()
      return
    if "stream" not in body:
      self._send(f"{self.path} {self.headers['Authorization']} {body}")
      return
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.end_headers()
    for i in range(3):
      self.wfile.write(f"data: {i}\n\n".encode())
      self.wfile.flush()
      if i == 0:
        self.server.go_on.wait(10)
    self.close_connection = True

  def _send(self, text: str):
    self.send_response(418)
    self.send_header("Content-Length", str(len(text)))
    self.end_headers()
    self.wfile.write(text.encode())


_HI = {"role": "user", "content": "Hi"}


class MediaServerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(
        mock.patch.object(media_server._Handler, "log_message")  # pylint: disable=protected-access
    )
    self.asked = []
    self.failure = self.late_failure = None
    self.more = 0
    self.rate = 8000
    self.left = threading.Event()
    self.chat = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Chat)
    self.chat.go_on = threading.Event()
    self.chat.full = threading.Event()
    self.chat.lock = threading.Lock()
    self.chat.now = self.chat.most = 0
    self._start(self.chat)
    self.server = self._serve(self.chat.server_port)

  def _start(self, server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)

  def _serve(self, chat_port: int | None, servers=None):
    process = mock.Mock(ask=self._answer)
    media = {
        name: media_server.Media(runners.ModelInfo(apis=apis), process)
        for name, apis in (
            ("ear", {runners.AUDIO_TRANSCRIPTIONS: ["language"]}),
            ("voice", {runners.AUDIO_SPEECH: ["voice"]}),
            ("one-voice", {runners.AUDIO_SPEECH: []}),
            ("brush", {runners.IMAGES_GENERATIONS: ["seed", "size"]}),
            ("mind", {runners.CHAT_COMPLETIONS: ["max_completion_tokens"]}),
            ("vec", {runners.EMBEDDINGS: ["dimensions"]}),
            (
                "omni",
                {
                    runners.CHAT_COMPLETIONS: [
                        "input_audio",
                        "modalities",
                        "audio",
                    ]
                },
            ),
        )
    }
    server = media_server.Server("127.0.0.1", 0, media, chat_port, servers)
    self._start(server)
    return server

  def _answer(self, api: str, request):
    self.asked.append((api, request))
    if self.failure:
      raise self.failure
    try:
      if api == runners.CHAT_COMPLETIONS:
        yield from self._talk()
        return
      if api == runners.EMBEDDINGS:
        for i, text in enumerate(request["input"]):
          piece = {"embedding": [float(i), float(len(text))]}
          if i == len(request["input"]) - 1:
            piece["usage"] = {"prompt_tokens": len(request["input"]) * 2}
          yield piece
        return
      yield {"text": " hel", "audio": b"\1\0", "sample_rate": self.rate}
      if self.late_failure:
        raise self.late_failure
      for _ in range(self.more):
        yield {"audio": b"\3\0"}
      yield {"text": "lo", "audio": b"\2\0", "image": b"PNG"}
    except GeneratorExit:
      self.left.set()
      raise

  def _talk(self):
    for text in ("He", "llo", *(["."] * self.more)):
      yield {"content": text}
    if self.late_failure:
      raise self.late_failure
    usage = {"prompt_tokens": 3, "completion_tokens": 2}
    yield {"finish_reason": "length", "usage": usage}

  def _chat(self, server=None, **fields):
    fields = {"model": "mind", "messages": [_HI], **fields}
    status, body = self._ask("/v1/chat/completions", fields, server=server)
    return status, body.decode()

  def _ask(self, path, body=None, headers=None, method="POST", server=None):
    connection = http.client.HTTPConnection(
        "127.0.0.1", (server or self.server).server_port, timeout=20
    )
    self.addCleanup(connection.close)
    if isinstance(body, dict):
      body = json.dumps(body)
      headers = {"Content-Type": "application/json", **(headers or {})}
    connection.request(method, path, body, headers or {})
    answer = connection.getresponse()
    return answer.status, answer.read()

  def _form(self, audio: bytes, **fields: str):
    parts = [
        f'--XyZ\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
        for k, v in fields.items()
    ]
    head = (
        '--XyZ\r\nContent-Disposition: form-data; name="file";'
        ' filename="a b.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    )
    body = "".join(parts).encode() + head.encode() + audio + b"\r\n--XyZ--\r\n"
    return body, {"Content-Type": "multipart/form-data; boundary=XyZ"}

  def test_retrieve_model_cors_and_chat_errors(self):
    status, body = self._ask("/v1/models/mind", method="GET")
    self.assertEqual((status, json.loads(body)["id"]), (200, "mind"))
    status, body = self._ask("/v1/models/missing", method="GET")
    self.assertEqual(status, 404)
    self.assertEqual(json.loads(body)["error"]["code"], "model_not_found")

    # Local-origin CORS preflight succeeds; non-local is still 403.
    connection = http.client.HTTPConnection(
        "127.0.0.1", self.server.server_port, timeout=20
    )
    self.addCleanup(connection.close)
    connection.request(
        "OPTIONS",
        "/v1/chat/completions",
        headers={"Origin": "http://localhost:3000"},
    )
    resp = connection.getresponse()
    resp.read()
    self.assertEqual(resp.status, 204)
    self.assertEqual(
        resp.getheader("Access-Control-Allow-Origin"), "http://localhost:3000"
    )

    # Forwarded backend and streaming PCM responses include CORS for localhost.
    connection.request(
        "POST",
        "/v1/x",
        body="text",
        headers={"Origin": "http://localhost:3000"},
    )
    resp = connection.getresponse()
    resp.read()
    self.assertEqual(
        resp.getheader("Access-Control-Allow-Origin"), "http://localhost:3000"
    )

    self.rate = 24000
    pcm_body = json.dumps(
        {"model": "voice", "input": "Hi", "response_format": "pcm"}
    )
    connection.request(
        "POST",
        "/v1/audio/speech",
        body=pcm_body,
        headers={
            "Content-Type": "application/json",
            "Origin": "http://localhost:3000",
        },
    )
    resp = connection.getresponse()
    resp.read()
    self.assertEqual(resp.status, 200)
    self.assertEqual(
        resp.getheader("Access-Control-Allow-Origin"), "http://localhost:3000"
    )

    # Disallowed or duplicate Origin gets 403 without echoing ACAO.
    bad_conn = http.client.HTTPConnection(
        "127.0.0.1", self.server.server_port, timeout=20
    )
    self.addCleanup(bad_conn.close)
    bad_conn.request(
        "GET", "/v1/models", headers={"Origin": "https://evil.example"}
    )
    resp = bad_conn.getresponse()
    resp.read()
    self.assertEqual(resp.status, 403)
    self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))

    raw = self._raw(
        b"GET /v1/models HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Origin: http://localhost\r\n"
        b"Origin: https://evil.example\r\n\r\n"
    )
    self.assertStartsWith(raw, b"HTTP/1.1 403")
    self.assertNotIn(b"Access-Control-Allow-Origin", raw)

    # Without chat_port, wrong Content-Type, malformed JSON, and missing model
    # return 400 (even when the body names an existing chat model).
    solo = self._serve(None)
    self.assertEqual(
        self._ask(
            "/v1/chat/completions",
            json.dumps({"model": "mind", "messages": [_HI]}),
            server=solo,
        )[0],
        400,
    )
    self.assertEqual(
        self._ask(
            "/v1/chat/completions",
            "{bad",
            {"Content-Type": "application/json"},
            server=solo,
        )[0],
        400,
    )
    self.assertEqual(
        self._ask("/v1/chat/completions", {"messages": [_HI]}, server=solo)[0],
        400,
    )
    self.assertEqual(
        self._ask(
            "/v1/chat/completions",
            {"model": "nope", "messages": [_HI]},
            server=solo,
        )[0],
        404,
    )

  def test_health(self):
    status, body = self._ask("/health", method="GET")
    self.assertEqual((status, json.loads(body)), (200, {"status": "ok"}))
    status, body = self._ask("/health", method="HEAD")
    self.assertEqual((status, body), (200, b""))

  def test_embeddings(self):
    status, body = self._ask("/v1/embeddings", {"model": "vec", "input": "hi"})
    self.assertEqual(status, 200)
    data = json.loads(body)
    self.assertEqual(data["object"], "list")
    self.assertEqual(data["model"], "vec")
    self.assertEqual(
        data["data"],
        [{"object": "embedding", "index": 0, "embedding": [0.0, 2.0]}],
    )
    self.assertEqual(data["usage"], {"prompt_tokens": 2, "total_tokens": 2})

    # Batch + base64 (default of the official OpenAI Python SDK).
    status, body = self._ask(
        "/v1/embeddings",
        {
            "model": "vec",
            "input": ["a", "bc"],
            "encoding_format": "base64",
            "dimensions": 2,
        },
    )
    self.assertEqual(status, 200)
    items = json.loads(body)["data"]
    self.assertLen(items, 2)
    self.assertEqual(
        struct.unpack("<2f", base64.b64decode(items[1]["embedding"])),
        (1.0, 2.0),
    )

    for bad in (
        {"model": "vec", "input": [123]},
        {"model": "vec", "input": [""]},
        {"model": "vec", "input": ["   "]},
        {"model": "vec", "input": "hi", "encoding_format": "int8"},
        {"model": "vec", "input": "hi", "dimensions": 0},
        {"model": "vec", "input": "hi", "dimensions": True},
    ):
      with self.subTest(bad):
        self.assertEqual(self._ask("/v1/embeddings", bad)[0], 400)

    # Runner ignoring requested `dimensions` yields 500 instead of mismatched 200.
    status, body = self._ask(
        "/v1/embeddings", {"model": "vec", "input": "hi", "dimensions": 3}
    )
    self.assertEqual(status, 500)
    self.assertIn(b"Expected embedding of length 3", body)

    # Unknown model falls through to the chat server when configured.
    self.assertEqual(
        self._ask("/v1/embeddings", {"model": "other", "input": "hi"})[0], 418
    )

  def test_responses_bridge_for_engine_runner(self):
    status, body = self._ask(
        "/v1/responses",
        {"model": "mind", "input": "hi", "max_output_tokens": 5},
    )
    self.assertEqual(status, 200)
    data = json.loads(body)
    self.assertEqual(data["object"], "response")
    self.assertEqual(data["output_text"], "Hello")
    self.assertEqual(data["status"], "incomplete")  # _talk finishes with length
    self.assertEqual(data["usage"]["input_tokens"], 3)

    # Streaming SSE emits output_text.delta and response.completed.
    status, body = self._ask(
        "/v1/responses",
        {"model": "mind", "input": "hi", "stream": True},
    )
    self.assertEqual(status, 200)
    text = body.decode()
    self.assertIn("event: response.output_text.delta\n", text)
    self.assertIn("event: response.incomplete\n", text)

    # Unknown model still forwards to chat_port when configured.
    self.assertEqual(
        self._ask("/v1/responses", {"model": "other", "input": "hi"})[0], 418
    )

  def test_chunked_sse_reuses_client_connection_and_pool_reuses_upstream(self):
    # Two consecutive HTTP/1.1 streaming SSE turns keep the same TCP socket.
    conn = http.client.HTTPConnection(
        "127.0.0.1", self.server.server_port, timeout=20
    )
    self.addCleanup(conn.close)
    payload = json.dumps(
        {"model": "mind", "messages": [_HI], "stream": True}
    ).encode()
    headers = {"Content-Type": "application/json"}
    conn.request("POST", "/v1/chat/completions", payload, headers)
    r1 = conn.getresponse()
    self.assertEqual(r1.getheader("Transfer-Encoding"), "chunked")
    r1.read()
    local_addr = conn.sock.getsockname()
    conn.request("POST", "/v1/chat/completions", payload, headers)
    r2 = conn.getresponse()
    r2.read()
    self.assertEqual(conn.sock.getsockname(), local_addr)

    # HTTP/1.0 SSE falls back to raw body without chunked framing.
    with socket.create_connection(self.server.server_address, timeout=20) as s:
      s.sendall(
          b"POST /v1/chat/completions HTTP/1.0\r\n"
          b"Content-Type: application/json\r\n"
          b"Content-Length: %d\r\n\r\n%s" % (len(payload), payload)
      )
      raw = b"".join(iter(lambda: s.recv(4096), b""))
    self.assertNotIn(b"chunked", raw.lower())
    self.assertIn(b"data: [DONE]", raw)

    # Upstream keep-alive connections are reused across forwarded GETs.
    client_ports: list[int] = []

    class _KeepAlive(http.server.BaseHTTPRequestHandler):
      protocol_version = "HTTP/1.1"

      def do_GET(self):  # pylint: disable=invalid-name
        client_ports.append(self.client_address[1])
        body = json.dumps({"data": [{"id": "c"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

      def log_message(self, *args):  # pylint: disable=arguments-differ
        pass

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _KeepAlive)
    self._start(upstream)
    pooled = self._serve(upstream.server_port)
    self.assertEqual(
        self._ask("/v1/models", method="GET", server=pooled)[0], 200
    )
    self.assertEqual(
        self._ask("/v1/models", method="GET", server=pooled)[0], 200
    )
    self.assertEqual(client_ports[0], client_ports[1])

    # Pool discards idle sockets with unsolicited bytes and rejects releases
    # after close().
    pool = media_server._ConnectionPool()  # pylint: disable=protected-access
    left, right = socket.socketpair()
    self.addCleanup(left.close)
    self.addCleanup(right.close)
    dirty = http.client.HTTPConnection("127.0.0.1", 1)
    dirty.sock = left
    right.sendall(b"HTTP/1.1 408 Request Timeout\r\n\r\n")
    pool.release(1, dirty)
    _, reused = pool.acquire(1)
    self.assertFalse(reused)
    self.assertIsNone(dirty.sock)

    pool.close()
    a, b = socket.socketpair()
    self.addCleanup(a.close)
    self.addCleanup(b.close)
    late = http.client.HTTPConnection("127.0.0.1", 1)
    late.sock = a
    pool.release(1, late)
    self.assertIsNone(late.sock)

  def test_api_key_authentication(self):
    process = mock.Mock(ask=self._answer)
    media = {
        "mind": media_server.Media(
            runners.ModelInfo(apis={runners.CHAT_COMPLETIONS: []}), process
        )
    }
    secured = media_server.Server(
        "127.0.0.1", 0, media, None, api_key="top-secret"
    )
    self._start(secured)

    # /health with a model body must NOT start or forward to a ServerRunner.
    own = mock.Mock()
    secured_with_own = media_server.Server(
        "127.0.0.1", 0, media, None, {"org/own": own}, api_key="top-secret"
    )
    self._start(secured_with_own)
    self.assertEqual(
        self._ask(
            "/health",
            {"model": "org/own"},
            method="GET",
            server=secured_with_own,
        ),
        (200, b'{"status": "ok"}'),
    )
    own.start.assert_not_called()

    # /health and OPTIONS remain accessible without a key.
    self.assertEqual(self._ask("/health", method="GET", server=secured)[0], 200)
    self.assertEqual(
        self._ask("/v1/models", method="OPTIONS", server=secured)[0], 204
    )
    conn = http.client.HTTPConnection(
        "127.0.0.1", secured.server_port, timeout=20
    )
    self.addCleanup(conn.close)
    conn.request("OPTIONS", "/v1/models")
    opt_resp = conn.getresponse()
    opt_resp.read()
    self.assertIn(
        "X-API-Key", opt_resp.getheader("Access-Control-Allow-Headers") or ""
    )
    conn.request("GET", "/v1/models")
    unauth = conn.getresponse()
    unauth.read()
    self.assertEqual(unauth.status, 401)
    self.assertEqual(unauth.getheader("Connection"), "close")

    # Missing or wrong key -> 401.
    status, body = self._ask("/v1/models", method="GET", server=secured)
    self.assertEqual(status, 401)
    self.assertEqual(json.loads(body)["error"]["code"], "invalid_api_key")
    self.assertEqual(
        self._ask(
            "/v1/models",
            method="GET",
            headers={"Authorization": "Bearer wrong"},
            server=secured,
        )[0],
        401,
    )

    # Valid Bearer or X-API-Key -> 200.
    self.assertEqual(
        self._ask(
            "/v1/models",
            method="GET",
            headers={"Authorization": "Bearer top-secret"},
            server=secured,
        )[0],
        200,
    )
    self.assertEqual(
        self._ask(
            "/v1/models",
            method="GET",
            headers={"X-API-Key": "top-secret"},
            server=secured,
        )[0],
        200,
    )

  def test_server_runner_max_concurrent_queues_excess_requests(self):
    active = 0
    peak = 0
    lock = threading.Lock()
    entered = threading.Event()
    gate = threading.Event()

    class _Slow(http.server.BaseHTTPRequestHandler):

      def do_POST(self):  # pylint: disable=invalid-name
        nonlocal active, peak
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        with lock:
          active += 1
          peak = max(peak, active)
        entered.set()
        gate.wait(5)
        with lock:
          active -= 1
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

      def log_message(self, *args):  # pylint: disable=arguments-differ
        pass

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    self._start(upstream)
    own = mock.Mock(max_concurrent=1)
    own.start.return_value = upstream.server_port
    server = self._serve(None, {"org/slow": own})

    results: list[int] = []

    def call():
      results.append(
          self._ask(
              "/v1/chat/completions", {"model": "org/slow"}, server=server
          )[0]
      )

    places = server.places_for("org/slow", 1)
    assert places is not None
    orig_acquire = places.acquire
    waiters: set[int] = set()
    two_queued = threading.Event()

    def tracked_acquire(*args, **kwargs):
      if "timeout" in kwargs:
        with lock:
          waiters.add(threading.get_ident())
          if len(waiters) >= 2:
            two_queued.set()
      return orig_acquire(*args, **kwargs)

    with mock.patch.object(places, "acquire", tracked_acquire):
      threads = [threading.Thread(target=call) for _ in range(3)]
      for t in threads:
        t.start()
      self.assertTrue(entered.wait(5))
      self.assertTrue(two_queued.wait(5))
      self.assertEqual(peak, 1)
      gate.set()
      for t in threads:
        t.join(5)
    self.assertEqual(results, [200, 200, 200])
    self.assertEqual(peak, 1)

    with self.assertRaises(ValueError):
      runners.Server(command=("x",), max_concurrent=0)

  def test_chat_stop_sequence_handled_for_runners_without_stop(self):
    status, body = self._chat(stop="ll")
    self.assertEqual(status, 200)
    choice = json.loads(body)["choices"][0]
    self.assertEqual(choice["message"]["content"], "He")
    self.assertEqual(choice["finish_reason"], "stop")
    # `mind` does not declare `stop`, so it was stripped before calling it.
    self.assertNotIn("stop", self.asked[-1][1])

    status, body = self._chat(stop="ll", stream=True)
    self.assertEqual(status, 200)
    chunks = [
        json.loads(line[6:])
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    self.assertEqual(text, "He")
    self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

  def test_chat(self):
    status, body = self._chat(max_tokens=5)
    message = json.loads(body)["choices"][0]["message"]
    self.assertEqual((status, message["content"]), (200, "Hello"))
    request = {"messages": [_HI], "max_completion_tokens": 5}
    self.assertEqual(self.asked, [(runners.CHAT_COMPLETIONS, request)])
    status, body = self._chat(stream=True)
    self.assertEqual(status, 200)
    self.assertEndsWith(body, "data: [DONE]\n\n")
    # Other models are for the chat server.
    self.assertEqual(self._chat(model="chat")[0], 418)
    self.assertEqual(self._chat(server=self._serve(None), model="x")[0], 404)

  def test_failures_in_a_chat(self):
    self.assertEqual(self._chat(messages=[])[0], 400)
    status, body = self._chat(tools=[{"function": {"name": "f"}}])
    self.assertEqual((status, "does not know tools" in body), (400, True))
    self.assertEmpty(self.asked)
    self.late_failure = runners.Error("gone")
    status, body = self._chat(stream=True)
    self.assertEqual((status, '"message": "gone"' in body), (200, True))
    for error, code in (
        (ValueError("long"), 400),
        (runners.Error("gone"), 500),
    ):
      self.failure = error
      for stream in (False, True):
        status, body = self._chat(stream=stream)
        self.assertEqual((status, str(error) in body), (code, True))

  def test_only_post_asks_a_model(self):
    fields = {"model": "mind", "messages": [_HI]}
    status, _ = self._ask("/v1/chat/completions", fields, method="PUT")
    self.assertNotEqual(status, 200)
    self.assertEmpty(self.asked)

  def test_a_client_that_leaves_ends_the_answer(self):
    self.more = 10**7
    self.rate = 24000
    chat = {"model": "mind", "messages": [_HI]}
    speech = {"model": "voice", "input": "Hi"}
    for path, fields in (
        ("/v1/chat/completions", chat),
        ("/v1/chat/completions", {**chat, "stream": True}),
        ("/v1/audio/speech", speech),
        ("/v1/audio/speech", {**speech, "response_format": "pcm"}),
    ):
      self.left.clear()
      body = json.dumps(fields)
      connection = http.client.HTTPConnection(
          "127.0.0.1", self.server.server_port
      )
      headers = {"Content-Type": "application/json"}
      connection.request("POST", path, body, headers)
      connection.close()
      self.assertTrue(self.left.wait(10))

  def test_transcription(self):
    sound = os.urandom(5000) + b"\r\n--Xy\r\n\r\n\0\r\n"
    path = "/v1/audio/transcriptions"
    status, body = self._ask(path, *self._form(sound, model="ear"))
    self.assertEqual((status, json.loads(body)), (200, {"text": "hello"}))
    api = runners.AUDIO_TRANSCRIPTIONS
    self.assertEqual(self.asked, [(api, {"file": sound})])
    form = self._form(b"x", model="ear", language="en", response_format="text")
    self.assertEqual(self._ask(path, *form), (200, b"hello\n"))
    self.assertEqual(self.asked[1], (api, {"file": b"x", "language": "en"}))

  def test_speech(self):
    body = {"model": "voice", "input": "Hi", "voice": "a", "speed": 1.0}
    status, sound = self._ask("/v1/audio/speech", {**body, "user": "me"})
    self.assertEqual(status, 200)
    with wave.open(io.BytesIO(sound)) as f:
      self.assertEqual((f.getframerate(), f.getnchannels()), (8000, 1))
      self.assertEqual(f.readframes(9), b"\1\0\2\0")
    self.assertEqual(
        self.asked, [(runners.AUDIO_SPEECH, {"input": "Hi", "voice": "a"})]
    )

  def test_speech_while_it_is_made(self):
    body = {"model": "voice", "input": "Hi", "response_format": "pcm"}
    status, answer = self._ask("/v1/audio/speech", body)
    self.assertEqual((status, b"Use wav" in answer), (400, True))
    self.rate = 24000
    self.assertEqual(self._ask("/v1/audio/speech", body), (200, b"\1\0\2\0"))
    with socket.create_connection(self.server.server_address) as s:
      sent = json.dumps(body).encode()
      s.sendall(
          b"POST /v1/audio/speech HTTP/1.0\r\nContent-Type: application/json"
          b"\r\nContent-Length: %d\r\n\r\n%s" % (len(sent), sent)
      )
      answer = b"".join(iter(lambda: s.recv(999), b""))
    self.assertEqual(answer.split(b"\r\n\r\n", 1)[1], b"\1\0\2\0")
    self.assertNotIn(b"chunked", answer)
    self.late_failure = runners.Error("gone")
    with self.assertRaises(http.client.IncompleteRead):
      self._ask("/v1/audio/speech", body)
    self.failure = ValueError("no such voice")
    self.assertEqual(self._ask("/v1/audio/speech", body)[0], 400)

  def test_a_model_with_one_voice(self):
    body = {"model": "one-voice", "input": "Hi", "voice": "alloy"}
    self.assertEqual(self._ask("/v1/audio/speech", body)[0], 200)
    self.assertEqual(self.asked, [(runners.AUDIO_SPEECH, {"input": "Hi"})])

  def test_images(self):
    body = {"model": "brush", "prompt": "fox", "n": 2, "size": "64x32"}
    status, answer = self._ask("/v1/images/generations", body)
    self.assertEqual(status, 200)
    image = {"b64_json": base64.b64encode(b"PNG").decode()}
    self.assertEqual(json.loads(answer)["data"], [image, image])
    ask = {"prompt": "fox", "size": "64x32"}
    self.assertEqual([a[1] for a in self.asked], [ask, {**ask, "seed": 1}])
    body = {"model": "brush", "prompt": "fox", "seed": 0, "size": "auto"}
    self.assertEqual(self._ask("/v1/images/generations", body)[0], 200)
    self.assertEqual(self.asked[2][1], {"prompt": "fox", "seed": 0})
    body = {"model": "brush", "prompt": "auto", "seed": 2**31 - 1, "n": 2}
    self.assertEqual(self._ask("/v1/images/generations", body)[0], 200)
    self.assertEqual(self.asked[4][1], {"prompt": "auto", "seed": 0})

  def test_wrong_requests(self):
    speech, images = "/v1/audio/speech", "/v1/images/generations"
    ask = {"model": "voice", "input": "Hi"}
    draw = {"model": "brush", "prompt": "fox"}
    for path, body, status, message in (
        (speech, {**ask, "model": "no"}, 404, "No model 'no'"),
        (speech, {**ask, "model": "brush"}, 404, "No model 'brush'"),
        (speech, {"input": "Hi"}, 400, "model is missing"),
        (speech, {**ask, "input": " "}, 400, "input is missing"),
        (
            speech,
            {**ask, "response_format": "mp3"},
            400,
            "can only be wav or pcm",
        ),
        (speech, {**ask, "speed": 2}, 400, "speed can only be 1"),
        (speech, {**ask, "input": ["Hi"]}, 400, "input must be text"),
        (speech, {**ask, "instructions": "sing"}, 400, "It knows: voice"),
        (images, {**draw, "n": 50}, 400, "from 1 to 4"),
        (images, {**draw, "seed": "x"}, 400, "seed must be"),
        (images, {**draw, "n": 0}, 400, "n must be"),
        (images, {**draw, "n": True}, 400, "n must be"),
        (speech, {**ask, "speed": True}, 400, "speed can only be 1"),
        (images, {**draw, "response_format": "url"}, 400, "b64_json"),
        ("/v1/audio/transcriptions", ask, 400, "multipart/form-data"),
    ):
      with self.subTest(message):
        got, answer = self._ask(path, body)
        self.assertEqual(got, status)
        self.assertIn(message, json.loads(answer)["error"]["message"])
    status, _ = self._ask(
        speech, json.dumps(ask), {"Content-Type": "text/plain"}
    )
    self.assertEqual(status, 400)
    self.assertEqual(self._ask(speech, "[", {})[0], 400)
    self.assertEqual(self._ask(speech, method="GET")[0], 405)
    self.assertEmpty(self.asked)

  def test_web_pages_of_other_sites(self):
    port = self.server.server_port
    for headers, status in (
        ({"Origin": "https://example.com"}, 403),
        ({"Origin": "null"}, 403),
        ({"Origin": "https://example.com@localhost"}, 403),
        ({"Host": "[bad]"}, 403),
        ({"Host": f"example.com@localhost:{port}"}, 403),
        ({"Host": f"LOCALHOST:{port}"}, 418),
        ({"Host": f"evil.example:{port}"}, 403),
        ({"Origin": "http://localhost:3000"}, 418),
        ({"Host": f"localhost:{port}"}, 418),
        ({"Host": f"[::1]:{port}"}, 418),
    ):
      with self.subTest(headers):
        self.assertEqual(self._ask("/v1/x", "text", headers)[0], status)

  def _connect(self, model: str, **headers: str) -> socket.socket:
    connection = socket.create_connection(self.server.server_address, 20)
    self.addCleanup(connection.close)
    headers = {
        "Upgrade": "websocket",
        "Connection": "Upgrade",
        "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
        "Sec-WebSocket-Version": "13",
    } | headers
    lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    connection.sendall(
        f"GET /v1/realtime?model={model} HTTP/1.1\r\n{lines}\r\n".encode()
    )
    return connection

  def test_a_conversation_by_voice(self):
    connection = self._connect("omni")
    file = connection.makefile("rb")
    head = b"".join(iter(file.readline, b"\r\n"))
    self.assertStartsWith(head, b"HTTP/1.1 101 ")
    self.assertIn(b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", head)  # From RFC 6455.

    def read():
      first, size = file.read(2)
      if size == 126:
        size = int.from_bytes(file.read(2), "big")
      return first, file.read(size)

    def write(first: int, text: bytes):
      mask = b"\1\2\3\4"
      data = bytes(x ^ mask[i % 4] for i, x in enumerate(text))
      connection.sendall(bytes((first, 0x80 | len(text))) + mask + data)

    self.assertEqual(json.loads(read()[1])["type"], "session.created")
    write(0x89, b"ping")
    self.assertEqual(read(), (0x8A, b"ping"))
    write(
        0x81,
        b'{"type": "conversation.item.create", "item": {"type": "message",'
        b' "role": "user"}}',
    )
    self.assertEqual(json.loads(read()[1])["type"], "conversation.item.added")
    write(0x01, b'{"type": "response.')  # In two parts.
    write(0x80, b'create"}')
    self.assertEqual(json.loads(read()[1])["type"], "response.created")
    while json.loads(read()[1])["type"] != "response.done":
      pass
    for wrong in (b"[]", b"{", b'{"type": "x"}', b"\xe4\xbd\xa0"):
      write(0x81, wrong)
      self.assertEqual(json.loads(read()[1])["type"], "error")
    write(0x88, b"")
    self.assertEqual(read()[0], 0x88)
    self.assertEqual(file.read(), b"")

  def test_connections_that_cannot_talk(self):
    for model, headers, status in (
        ("mind", {}, 404),
        ("none", {}, 404),
        ("omni", {"Upgrade": "h2c"}, 426),
        ("omni", {"Sec-WebSocket-Version": "8"}, 426),
        ("omni", {"Origin": "https://example.com"}, 403),
    ):
      with self.subTest(model=model, **headers):
        answer = self._connect(model, **headers).recv(99)
        self.assertStartsWith(answer, f"HTTP/1.1 {status}".encode())
    for frames, status in (
        (b"\x81\1x", 1002),  # Without a mask.
        (b"\x89\xfe\1\0mask" + b"x" * 256, 1002),  # A long ping.
        (b"\x09\x80mask", 1002),  # A part of a ping.
        (b"\x82\x80mask", 1003),
        (b"\x81\x81\0\0\0\0\xff", 1007),
        (b"\x81\xff" + (1 << 40).to_bytes(8, "big") + b"mask", 1009),
    ):
      with self.subTest(frames[:9]):
        connection = self._connect("omni")
        file = connection.makefile("rb")
        connection.sendall(frames)
        self.assertEndsWith(
            file.read(), b"\x88\2" + status.to_bytes(2, "big")
        )

  def test_browsers_offer_their_key_as_a_protocol(self):
    self.server.api_key = "secret"
    for offer, status in (
        ("realtime, openai-insecure-api-key.secret", b"101"),
        ("realtime, openai-insecure-api-key.guess", b"401"),
        ("realtime", b"401"),
    ):
      with self.subTest(offer):
        connection = self._connect("omni", **{"Sec-WebSocket-Protocol": offer})
        answer = connection.recv(999)
        self.assertStartsWith(answer, b"HTTP/1.1 " + status)
        self.assertEqual(
            b"Sec-WebSocket-Protocol: realtime\r\n" in answer, status == b"101"
        )

  def test_a_client_that_takes_nothing_does_not_hold_the_model(self):
    self.enterContext(mock.patch.object(media_server, "_SEND_SECONDS", 1))
    self.more = 10**6
    connection = self._connect("omni")
    part = {"type": "input_text", "text": "Hi"}
    item = {"type": "message", "role": "user", "content": [part]}
    for event in (
        {"type": "conversation.item.create", "item": item},
        {"type": "response.create"},
    ):
      text = json.dumps(event).encode()
      connection.sendall(bytes((0x81, 0xFE)) + len(text).to_bytes(2, "big"))
      connection.sendall(bytes(4) + text)
    self.assertTrue(self.left.wait(20))

  def _raw(self, request: bytes, *, leave: bool = True) -> bytes:
    address = ("127.0.0.1", self.server.server_port)
    with socket.create_connection(address, timeout=20) as s:
      s.sendall(request)
      if leave:
        s.shutdown(socket.SHUT_WR)
      return b"".join(iter(lambda: s.recv(65536), b""))

  def test_wrong_lengths_do_not_reach_the_chat_server(self):
    for head, status in (
        (b"Content-Length: 2\r\nContent-Length: 1000", b"400"),
        (b"Content-Length: 1000", b"400"),
        (b"Content-Length: +2", b"400"),
        (b"Content-Length: 999999999999", b"413"),
        (b"Transfer-Encoding: gzip, chunked", b"400"),
        (b"Transfer-Encoding:\r\nTransfer-Encoding: chunked", b"400"),
        (b"Transfer-Encoding: chunked\r\nContent-Length: 2", b"400"),
        (b"Origin: http://localhost\r\nOrigin: https://a.com", b"403"),
        (b"Host: localhost\r\nHost: a.com", b"403"),
    ):
      with self.subTest(head):
        answer = self._raw(b"POST /v1/x HTTP/1.1\r\n" + head + b"\r\n\r\nhi")
        self.assertStartsWith(answer, b"HTTP/1.1 " + status)
        self.assertEqual(answer.count(b"HTTP/1.1"), 1)

  def test_a_request_in_chunks(self):
    sent = json.dumps({"model": "voice", "input": "Hi"}).encode()
    chunks = b"5;a=b\r\n%s\r\n%X\r\n%s\r\n" % (
        sent[:5],
        len(sent) - 5,
        sent[5:],
    )
    head = (
        b"POST /v1/audio/speech HTTP/1.1\r\nContent-Type: application/json\r\n"
        b"Transfer-Encoding: Chunked\r\n\r\n"
    )
    last = b"GET /v1/models HTTP/1.1\r\nConnection: close\r\n\r\n"
    for end in (b"0\r\n\r\n", b"0\r\nA: b\r\n\r\n"):
      with self.subTest(end):
        # The next request starts right behind it.
        answer = self._raw(head + chunks + end + last, leave=False)
        self.assertEqual(answer.count(b"HTTP/1.1 200"), 2)
    self.assertEqual(
        self.asked, [(runners.AUDIO_SPEECH, {"input": "Hi"})] * 2
    )
    for wrong, status in (
        (chunks, b"400"),
        (chunks + b"0\r\n", b"400"),
        (chunks + b"0\r\n" + b"A: b\r\n" * 200 + b"\r\n", b"400"),
        (b"5\r\nhi", b"400"),
        (b"1\r\nhi\r\n0\r\n\r\n", b"400"),
        (b"-1\r\n", b"400"),
        (b"2\nhi\n0\n\n", b"400"),
        (b"FFFFFFFFFF\r\n", b"413"),
    ):
      with self.subTest(wrong):
        answer = self._raw(head + wrong)
        self.assertStartsWith(answer, b"HTTP/1.1 " + status)
        self.assertEqual(answer.count(b"HTTP/1.1"), 1)
    self.assertLen(self.asked, 2)

  def test_an_answer_that_is_cut_off_ends_the_connection(self):
    answer = self._raw(
        b"POST /v1/x HTTP/1.1\r\nContent-Length: 3\r\n\r\ncut"
        b"GET /v1/models HTTP/1.1\r\n\r\n"
    )
    self.assertEndsWith(answer, b"\r\n\r\npart")

  def test_failures_of_a_model(self):
    body = {"model": "voice", "input": "Hi"}
    for failure, status in (
        (ValueError("bad"), 400),
        (runners.Error("x"), 500),
    ):
      self.failure = failure
      self.assertEqual(self._ask("/v1/audio/speech", body)[0], status)

  def test_models_of_both_are_listed(self):
    for server, expected in (
        (
            self.server,
            [
                "chat",
                "ear",
                "voice",
                "one-voice",
                "brush",
                "mind",
                "vec",
                "omni",
            ],
        ),
        (
            self._serve(None),
            ["ear", "voice", "one-voice", "brush", "mind", "vec", "omni"],
        ),
    ):
      _, body = self._ask("/v1/models", method="GET", server=server)
      self.assertEqual([m["id"] for m in json.loads(body)["data"]], expected)

  def test_other_requests_go_to_the_chat_server(self):
    answer = self._ask("/v1/x?y=1", "text", {"Authorization": "Bearer k"})
    self.assertEqual(answer, (418, b"/v1/x?y=1 Bearer k text"))
    status, _ = self._ask("/v1/x", "text", server=self._serve(None))
    self.assertEqual(status, 404)

  def test_requests_for_a_server_of_a_runner_go_there_as_they_are(self):
    own = mock.Mock()
    own.start.return_value = self.chat.server_port
    server = self._serve(None, {"org/own": own})
    body = {"model": "org/own", "tools": [1], "new": "field"}
    for path in ("/v1/chat/completions", "/v1/audio/speech", "/v1/messages"):
      _, answer = self._ask(path, body, {"Authorization": "k"}, server=server)
      self.assertEqual(answer.decode(), f"{path} k {json.dumps(body)}")
    form, headers = self._form(b"sound", model="org/own")
    _, answer = self._ask(
        "/v1/audio/transcriptions", form, headers, server=server
    )
    self.assertEndsWith(answer, form)

    for body, expected in (
        ({"model": "chat"}, 404),
        ({"model": ["org/own"]}, 400),
        ("[1]", 400),
        ("{", 400),
        ("\xff", 400),
    ):
      status, _ = self._ask("/v1/chat/completions", body, server=server)
      self.assertEqual(status, expected)
    self.assertEqual(
        self._ask(
            "/v1/audio/speech", {"model": "voice", "input": "Hi"}, server=server
        ),
        (200, mock.ANY),
    )
    _, listed = self._ask("/v1/models", method="GET", server=server)
    self.assertEqual(json.loads(listed)["data"][-1]["id"], "org/own")

    own.start.side_effect = runners.Error("no memory")
    status, answer = self._ask("/v1/x", {"model": "org/own"}, server=server)
    self.assertEqual(status, 500)
    self.assertIn(b"no memory", answer)

  def test_a_stream_comes_as_it_is_made(self):
    connection = http.client.HTTPConnection(
        "127.0.0.1", self.server.server_port, timeout=20
    )
    self.addCleanup(connection.close)
    connection.request("POST", "/v1/chat/completions", "stream")
    answer = connection.getresponse()
    self.assertEqual(answer.getheader("Content-Type"), "text/event-stream")
    self.assertEqual(answer.read1(100), b"data: 0\n\n")
    self.chat.go_on.set()
    self.assertEqual(answer.read(), b"data: 1\n\ndata: 2\n\n")

  def test_expect_is_not_handed_on(self):
    # The server would answer it at once, long before the real answer.
    with mock.patch.object(_Chat, "handle_expect_100") as expect:
      _, answer = self._ask("/v1/x", "text", {"Expect": "100-continue"})
    self.assertIn(b"text", answer)
    expect.assert_not_called()

  def test_many_open_files(self):
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    if resource.RLIM_INFINITY != limits[1] < 2048:
      self.skipTest("Not so many files can be open here.")
    if resource.RLIM_INFINITY != limits[0] < 2048:
      resource.setrlimit(resource.RLIMIT_NOFILE, (2048, limits[1]))
      self.addCleanup(resource.setrlimit, resource.RLIMIT_NOFILE, limits)
    files = [os.dup(1) for _ in range(1100)]
    for file in files:
      self.addCleanup(os.close, file)
    self.assertEqual(self._chat()[0], 200)
    self.assertEqual(self._ask("/v1/x", "text")[0], 418)

  def test_a_client_that_leaves_while_it_waits_is_not_asked_for(self):
    places = self.server.chat_places
    # Also if a place is free again before the first look at the client.
    for seconds in (0.02, 1):
      with self.subTest(seconds):
        for _ in range(4):
          self.assertTrue(places.acquire(timeout=5))
        waits = threading.Event()
        acquire = places.acquire

        def wait(*args, acquire=acquire, waits=waits, **kwargs):
          if "timeout" in kwargs:
            waits.set()
          return acquire(*args, **kwargs)

        with mock.patch.object(places, "acquire", wait):
          connection = http.client.HTTPConnection(
              "127.0.0.1", self.server.server_port
          )
          connection.request("POST", "/v1/chat/completions", "slow")
          self.assertTrue(waits.wait(10))
          connection.close()
          time.sleep(seconds)
          for _ in range(4):
            places.release()
          self.assertFalse(self.chat.go_on.wait(1))  # Nothing has come there.

  def test_many_chats_wait_for_the_server(self):
    ask = lambda: got.append(self._ask("/v1/chat/completions", "wait")[0])
    got = []
    threads = [threading.Thread(target=ask) for _ in range(20)]
    for thread in threads:
      thread.start()
    self.assertTrue(self.chat.full.wait(10))
    self.chat.go_on.set()
    for thread in threads:
      thread.join()
    self.assertEqual(got, [418] * 20)
    self.assertEqual(self.chat.most, 4)

  def test_a_client_that_leaves_ends_the_connection_to_the_server(self):
    fail = self.enterContext(
        mock.patch.object(media_server._Handler, "_fail")  # pylint: disable=protected-access
    )
    for reset in (False, True):
      self.chat.go_on.clear()
      connection = http.client.HTTPConnection(
          "127.0.0.1", self.server.server_port
      )
      connection.request("POST", "/v1/chat/completions", "slow")
      self.assertFalse(self.chat.go_on.wait(0.5))
      if reset:
        linger = struct.pack("ii", 1, 0)
        connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
      connection.close()
      self.assertTrue(self.chat.go_on.wait(10))
    fail.assert_not_called()

  def test_a_chat_server_that_is_gone(self):
    self.chat.shutdown()
    self.chat.server_close()
    self.assertEqual(self._ask("/v1/x", "text")[0], 502)
    self.assertEqual(self._ask("/v1/models", method="GET")[0], 502)


if __name__ == "__main__":
  absltest.main()
