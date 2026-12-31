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
import io
import json
import wave

from absl.testing import absltest
from litert_cli import runners
from litert_cli.core import chat_api

_HI = {"role": "user", "content": "Hi"}
_USAGE = {"prompt_tokens": 3, "completion_tokens": 2}
_TOOL = {"type": "function", "function": {"name": "f"}}
_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "f", "arguments": '{"x": 1}'},
}


def _fields(**more) -> dict[str, object]:
  return {"model": "m", "messages": [_HI], **more}


class ChatApiTest(absltest.TestCase):

  def _request(self, known=(), **fields) -> dict[str, object]:
    return chat_api.request(_fields(**fields), known)

  def test_there_is_one_way_to_say_a_thing(self):
    self.assertEqual(
        self._request(
            max_tokens=3,
            temperature=0,
            stop=None,
            n=1,
            stream=True,
            user="me",
            tools=[],
            tool_choice="auto",
            frequency_penalty=0.0,
            response_format={"type": "text"},
        ),
        {"messages": [_HI], "max_completion_tokens": 3, "temperature": 0},
    )
    request = self._request(max_tokens=3, max_completion_tokens=5, n=2)
    self.assertEqual((request["max_completion_tokens"], request["n"]), (5, 2))
    request = self._request(tools=[_TOOL], tool_choice="none")
    self.assertEqual(request, {"messages": [_HI]})

  def test_messages(self):
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    tool = {"role": "tool", "tool_call_id": "c1", "content": "7"}
    messages = [
        {"role": "developer", "content": parts},
        {"role": "assistant", "content": None, "tool_calls": [_CALL]},
        tool,
    ]
    request = self._request(messages=messages, tools=[_TOOL])
    self.assertEqual(
        request["messages"],
        [
            {"role": "system", "content": "ab"},
            {"role": "assistant", "content": "", "tool_calls": [_CALL]},
            tool,
        ],
    )
    self.assertEqual(request["tools"], [_TOOL])

  def test_pictures_are_for_models_that_can_see(self):
    parts = [{"type": "text", "text": "a"}, {"type": "image_url"}]
    messages = [{"role": "user", "content": parts}]
    request = self._request(["image_url"], messages=messages)
    self.assertEqual(request["messages"], messages)
    with self.assertRaisesRegex(ValueError, "does not take image_url"):
      self._request(messages=messages)

  def test_wrong_requests(self):
    bad_call = {**_CALL, "function": {"name": "f", "arguments": "{"}}
    for fields, message in (
        ({"messages": []}, "messages is missing"),
        ({"messages": ["Hi"]}, "needs a role"),
        ({"messages": [{"role": "user"}]}, "needs a content"),
        ({"messages": [{"role": "cat", "content": ""}]}, "no role 'cat'"),
        ({"messages": [{"role": "user", "content": ["a"]}]}, "a content"),
        (
            {"messages": [{"role": "user", "content": [{"type": ["text"]}]}]},
            "a content",
        ),
        (
            {"messages": [{"role": "assistant", "tool_calls": [bad_call]}]},
            "arguments in JSON",
        ),
        ({"tools": [{}]}, "function with a name"),
        ({"response_format": {"type": "xml"}}, "response_format"),
        ({"temperature": "hot"}, "temperature has the wrong type"),
        ({"seed": True}, "seed has the wrong type"),
        ({"max_tokens": 1.5}, "max_completion_tokens has the wrong type"),
        ({"max_tokens": 0}, "at least 1"),
        ({"tools": 1}, "tools has the wrong type"),
        ({"response_format": "json"}, "response_format has the wrong type"),
        ({"stream_options": [1]}, "stream_options has the wrong type"),
        ({"stream": "false"}, "stream must be true or false"),
        ({"stream_options": {"include_usage": 1}}, "include_usage must be"),
        (
            {"messages": [{"role": "user", "content": [{"type": "text"}]}]},
            "needs a text",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": None}],
                    }
                ]
            },
            "needs a text",
        ),
        (
            {"messages": [{**_HI, "tool_calls": 1}]},
            "tool_calls has the wrong type",
        ),
        (
            {
                "messages": [
                    {"role": "assistant", "tool_calls": [{**_CALL, "id": []}]}
                ]
            },
            "needs an id",
        ),
    ):
      with self.subTest(fields):
        with self.assertRaisesRegex(ValueError, message):
          self._request(**fields)

  def test_openai_validation_and_stop_normalization(self):
    self.assertEqual(self._request(stop="END")["stop"], ["END"])
    self.assertNotIn("stop", self._request(stop=""))
    self.assertEqual(self._request(stop=["a", "", "b"])["stop"], ["a", "b"])
    self.assertEqual(
        self._request(
            tools=[_TOOL],
            tool_choice={"type": "function", "function": {"name": "f"}},
        )["tool_choice"]["function"]["name"],
        "f",
    )
    for bad in (
        {"temperature": -0.1},
        {"temperature": 2.5},
        {"temperature": float("nan")},
        {"temperature": 10**400},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_p": 10**400},
        {"stop": [1]},
        {"messages": [{"role": "tool", "content": "ok"}]},
        {
            "tools": [_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "nope"}},
        },
        {"tool_choice": "invalid"},
        {"tool_choice": "required"},
        {"tools": [], "tool_choice": "required"},
    ):
      with self.subTest(bad):
        with self.assertRaises(ValueError):
          self._request(**bad)

  def test_apply_stop_splits_and_closes_early(self):
    closed = []

    def stream():
      try:
        yield {"reasoning_content": "END"}
        yield {"content": "Hello EN"}
        yield {"content": "D world"}
        yield {"content": "never reached"}
      finally:
        closed.append(True)

    got = list(chat_api.apply_stop(stream(), ["END"]))
    self.assertTrue(closed)
    self.assertEqual(
        got,
        [
            {"reasoning_content": "END"},
            {"content": "Hello "},
            {"finish_reason": "stop"},
        ],
    )
    self.assertEqual(chat_api.match_stop("ab", ["b", "ab"]), ("", "ab"))

    # Flushes buffered tail before tool_calls when no stop matches.
    got2 = list(
        chat_api.apply_stop(
            iter([{"content": "hi E"}, {"tool_calls": [_CALL]}]), ["END"]
        )
    )
    self.assertEqual("".join(p.get("content", "") for p in got2), "hi E")
    self.assertEqual(got2[-1]["tool_calls"], [_CALL])

    # None-valued metadata fields do not flush the buffer or miss split stops.
    empty = dict.fromkeys(("tool_calls", "finish_reason", "usage"))
    got_fixed = list(
        chat_api.apply_stop(
            iter([
                {**empty, "content": "Hi EN"},
                {**empty, "content": "D!"},
            ]),
            ["END"],
        )
    )
    self.assertEqual("".join(p.get("content") or "" for p in got_fixed), "Hi ")
    self.assertEqual(got_fixed[-1]["finish_reason"], "stop")

    # Combined final piece preserves finish_reason and usage at stream end.
    ans = chat_api.answer(
        _fields(),
        list(
            chat_api.apply_stop(
                iter([{
                    "content": "Hi E",
                    "finish_reason": "length",
                    "usage": _USAGE,
                }]),
                ["END"],
            )
        ),
    )
    self.assertEqual(ans["choices"][0]["message"]["content"], "Hi E")
    self.assertEqual(ans["choices"][0]["finish_reason"], "length")
    self.assertEqual(ans["usage"]["total_tokens"], 5)

    # Content-free trailing usage piece stays last after flushing buffer.
    ans2 = chat_api.answer(
        _fields(),
        list(
            chat_api.apply_stop(
                iter([{"content": "Hi E"}, {"usage": _USAGE}]), ["END"]
            )
        ),
    )
    self.assertEqual(ans2["choices"][0]["message"]["content"], "Hi E")
    self.assertEqual(ans2["usage"]["total_tokens"], 5)

    # reasoning_content on the same piece as a matched stop is preserved.
    ans3 = chat_api.answer(
        _fields(),
        list(
            chat_api.apply_stop(
                iter([{"reasoning_content": "hmm", "content": "Hi END tail"}]),
                ["END"],
            )
        ),
    )
    self.assertEqual(ans3["choices"][0]["message"]["reasoning_content"], "hmm")
    self.assertEqual(ans3["choices"][0]["message"]["content"], "Hi ")
    self.assertEqual(ans3["choices"][0]["finish_reason"], "stop")

    # Stop sequences are deduplicated and bounded.
    self.assertEqual(self._request(stop=["a", "b", "a"])["stop"], ["a", "b"])
    for bad in (
        {"stop": "x" * 257},
        {"stop": ["x" * 257]},
        {"stop": [f"s{i}" for i in range(65)]},
    ):
      with self.subTest(bad):
        with self.assertRaises(ValueError):
          self._request(**bad)

  def test_answer(self):
    pieces = [
        {"reasoning_content": "hm"},
        {"content": "He"},
        {"content": "llo"},
        {"finish_reason": "length", "usage": _USAGE},
    ]
    answer = chat_api.answer(_fields(), pieces)
    choice = answer["choices"][0]
    self.assertEqual(choice["finish_reason"], "length")
    self.assertEqual(
        choice["message"],
        {"role": "assistant", "content": "Hello", "reasoning_content": "hm"},
    )
    self.assertEqual(answer["usage"]["total_tokens"], 5)
    call = {"function": {"name": "f", "arguments": '{"x": "ü"}'}}
    pieces = [{"tool_calls": [call, call]}, pieces[-1]]
    choice = chat_api.answer(_fields(), pieces)["choices"][0]
    self.assertEqual(choice["finish_reason"], "tool_calls")
    self.assertIsNone(choice["message"]["content"])
    first, second = choice["message"]["tool_calls"]
    self.assertEqual(first["function"], call["function"])
    self.assertNotEqual(first["id"], second["id"])

  def _events(self, pieces, **fields):
    *events, done = chat_api.events(_fields(**fields), iter(pieces))
    self.assertEqual(done, "[DONE]")
    return [json.loads(e) for e in events]

  def test_events(self):
    call = {"function": {"name": "f", "arguments": "{}"}}
    events = self._events(
        [
            {"reasoning_content": "hm"},
            {"content": "Hi"},
            {"tool_calls": [call]},
            {"tool_calls": [call]},
            {"finish_reason": "stop", "usage": _USAGE},
        ],
        stream_options={"include_usage": True},
    )
    first, thought, text, one, two, end, usage = [
        e["choices"][0]["delta"] if e["choices"] else e["usage"] for e in events
    ]
    self.assertEqual(first, {"role": "assistant", "content": ""})
    self.assertEqual(thought, {"reasoning_content": "hm"})
    self.assertEqual(text, {"content": "Hi"})
    self.assertEqual(one["tool_calls"][0]["index"], 0)
    self.assertEqual(two["tool_calls"][0]["index"], 1)
    self.assertEqual(end, {})
    self.assertEqual(events[-2]["choices"][0]["finish_reason"], "tool_calls")
    self.assertEqual(usage["completion_tokens"], 2)

  def test_fields_that_are_none_are_not_there(self):
    empty = dict.fromkeys(
        ("content", "reasoning_content", "tool_calls", "usage", "finish_reason")
    )
    answer = chat_api.answer(_fields(), [{**empty, "content": "Hi"}, empty])
    self.assertEqual(answer["choices"][0]["message"]["content"], "Hi")
    self.assertEqual(answer["choices"][0]["finish_reason"], "stop")
    events = self._events([{**empty, "content": "Hi"}, empty])
    self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

  def test_failures(self):
    def fail(first: bool):
      if not first:
        yield {"content": "Hi"}
      raise runners.Error("gone")

    with self.assertRaises(runners.Error):
      next(chat_api.events(_fields(), fail(first=True)))
    events = list(chat_api.events(_fields(), fail(first=False)))
    self.assertIn("gone", events[-1])

  def test_audio_modalities_request_validation(self):
    # Default ["text"] is stripped so text-only models accept it.
    self.assertEqual(
        self._request(modalities=["text"]),
        {"messages": [_HI]},
    )
    req = self._request(
        modalities=["text", "audio"],
        audio={"voice": "af_heart", "format": "wav"},
    )
    self.assertEqual(req["modalities"], ["text", "audio"])
    self.assertEqual(req["audio"], {"voice": "af_heart", "format": "wav"})

    for bad, msg in (
        ({"modalities": []}, "non-empty list"),
        ({"modalities": ["video"]}, "non-empty list"),
        ({"modalities": "audio"}, "modalities has the wrong type"),
        ({"audio": "wav"}, "audio has the wrong type"),
        (
            {"modalities": ["text"], "audio": {"format": "wav"}},
            "audio requires 'audio' in modalities",
        ),
        (
            {"audio": {"format": "wav"}},
            "audio requires 'audio' in modalities",
        ),
        (
            {"modalities": ["text", "audio"], "audio": {"voice": 123}},
            "audio.voice must be text",
        ),
        (
            {"modalities": ["text", "audio"], "audio": {"format": "ogg"}},
            "audio.format must be wav or pcm16",
        ),
        (
            {
                "stream": True,
                "modalities": ["text", "audio"],
                "audio": {"format": "wav"},
            },
            "Streaming audio requires audio.format='pcm16'",
        ),
    ):
      with self.subTest(bad):
        with self.assertRaisesRegex(ValueError, msg):
          self._request(**bad)

    stream_pcm = self._request(
        stream=True,
        modalities=["text", "audio"],
        audio={"format": "pcm16"},
    )
    self.assertEqual(stream_pcm["audio"], {"format": "pcm16"})

  def test_answer_with_audio_wav_and_pcm(self):
    pieces = [
        {"content": "Hello "},
        {"content": "world"},
        {"audio": b"\x01\x00\x02\x00", "sample_rate": 24000},
        {"audio": b"\x03\x00\x04\x00", "sample_rate": 24000},
        {"finish_reason": "stop", "usage": _USAGE},
    ]
    ans = chat_api.answer(
        _fields(modalities=["text", "audio"], audio={"format": "wav"}), pieces
    )
    msg = ans["choices"][0]["message"]
    self.assertEqual(msg["content"], "Hello world")
    self.assertIn("audio", msg)
    self.assertTrue(msg["audio"]["id"].startswith("audio_"))
    self.assertEqual(msg["audio"]["transcript"], "Hello world")
    raw_wav = base64.b64decode(msg["audio"]["data"])
    with wave.open(io.BytesIO(raw_wav)) as wf:
      self.assertEqual(wf.getnchannels(), 1)
      self.assertEqual(wf.getsampwidth(), 2)
      self.assertEqual(wf.getframerate(), 24000)
      self.assertEqual(wf.readframes(4), b"\x01\x00\x02\x00\x03\x00\x04\x00")

    ans_pcm = chat_api.answer(
        _fields(modalities=["text", "audio"], audio={"format": "pcm16"}), pieces
    )
    self.assertEqual(
        base64.b64decode(ans_pcm["choices"][0]["message"]["audio"]["data"]),
        b"\x01\x00\x02\x00\x03\x00\x04\x00",
    )

  def test_events_stream_audio_deltas(self):
    events = self._events(
        [
            {"content": "Hi"},
            {"audio": b"\x01\x00", "sample_rate": 24000},
            {"audio": b"\x02\x00", "sample_rate": 24000},
            {"finish_reason": "stop"},
        ],
        modalities=["text", "audio"],
    )
    audio_deltas = [
        e["choices"][0]["delta"]["audio"]
        for e in events
        if "audio" in e["choices"][0]["delta"]
    ]
    self.assertLen(audio_deltas, 2)
    self.assertEqual(audio_deltas[0]["id"], audio_deltas[1]["id"])
    self.assertEqual(base64.b64decode(audio_deltas[0]["data"]), b"\x01\x00")
    self.assertEqual(base64.b64decode(audio_deltas[1]["data"]), b"\x02\x00")
    self.assertNotIn("sample_rate", audio_deltas[0])

    with self.assertRaisesRegex(
        ValueError, "Streaming audio requires audio.format='pcm16'"
    ):
      next(
          chat_api.events(
              _fields(
                  modalities=["text", "audio"], audio={"format": "wav"}
              ),
              iter([{"audio": b"\x01\x00", "sample_rate": 24000}]),
          )
      )


if __name__ == "__main__":
  absltest.main()
