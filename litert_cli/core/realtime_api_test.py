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

"""Tests for conversations by voice."""

import base64
import json
import threading

from absl.testing import absltest

from litert_cli import runners
from litert_cli.core import realtime_api

_FRAME = 480  # Samples in 20 ms.


def _sound(level: int, ms: int) -> bytes:
  one = level.to_bytes(2, "little", signed=True)
  other = (-level).to_bytes(2, "little", signed=True)
  return (one + other) * (ms * 12)


_WORD, _SILENCE = _sound(5000, 400), _sound(20, 600)


class EarTest(absltest.TestCase):

  def _hear(self, *sounds, size=1000, **settings):
    settings = {"threshold": 0.5, "silence_ms": 500, "padding_ms": 300} | (
        settings
    )
    ear = realtime_api.Ear(**settings)
    pcm = b"".join(sounds)
    heard = []
    for i in range(0, len(pcm), size):
      heard += ear.feed(pcm[i : i + size])
    return heard

  def test_an_utterance_has_what_was_said_before_it_was_noticed(self):
    start, utterance = self._hear(_SILENCE, _WORD, _SILENCE)

    self.assertIsNone(start)
    self.assertGreaterEqual(utterance.find(_WORD), 0)
    self.assertLess(len(utterance), len(_SILENCE + _WORD + _SILENCE))

  def test_a_short_pause_does_not_end_it(self):
    self.assertLen(
        self._hear(_SILENCE, _WORD, _sound(0, 300), _WORD, _SILENCE), 2
    )
    self.assertLen(
        self._hear(_WORD, _sound(0, 300), _WORD, _SILENCE, silence_ms=200), 4
    )

  def test_noise_is_not_speech(self):
    self.assertEmpty(self._hear(_sound(200, 3000)))
    self.assertEmpty(self._hear(_SILENCE, _sound(9000, 40), _SILENCE))
    self.assertEmpty(self._hear(_SILENCE, _sound(9000, 160), _SILENCE))

  def test_it_gets_used_to_a_loud_room(self):
    self.assertEmpty(self._hear(_sound(300, 5000), _sound(600, 400)))

  def test_it_still_hears_after_a_very_long_utterance(self):
    speech = (_sound(5000, 300) + _sound(20, 100)) * 80  # 32 s with gaps.
    heard = self._hear(speech, _SILENCE, size=100000)
    self.assertLen(heard, 4)
    self.assertNotEmpty(heard[3])
    heard = self._hear(_sound(900, 65000), size=100000)  # A loud room.
    self.assertLen(heard, 2)

  def test_a_very_long_utterance_is_cut(self):
    heard = self._hear(_sound(5000, 30080), size=100000)
    self.assertLen(heard, 2)
    self.assertLen(heard[1], 30 * 48000)


class SessionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.asked = []
    self.sent = []
    self.news = threading.Condition()
    self.go_on = threading.Event()
    self.go_on.set()
    self.failure = None
    self.words = ["Good ", "day"]
    self.closed = 0
    self.session = self._new_session(
        lambda name: None if name == "nobody" else self._ask
    )

  def _new_session(self, transcribe):
    session = realtime_api.Session("omni", self._ask, transcribe, self._send)
    self.thread = threading.Thread(target=session.run)
    self.thread.start()
    self.addCleanup(self.thread.join)
    self.addCleanup(session.close)
    self.addCleanup(self.go_on.set)
    return session

  def _ask(self, api, request):
    self.asked.append((api, request))
    if self.failure:
      raise self.failure
    try:
      if api == runners.AUDIO_TRANSCRIPTIONS:
        yield {"text": "Hello"}
        return
      yield {"content": self.words[0]}
      yield {"audio": b"\1\0" * 30000, "sample_rate": 24000}
      self.go_on.wait(20)
      yield {"content": self.words[1]}
      yield {"finish_reason": "stop"}
    finally:
      self.closed += 1

  def _send(self, event):
    json.dumps(event)
    with self.news:
      self.sent.append(event)
      self.news.notify_all()

  def _all(self, kind: str):
    return [e for e in self.sent if e["type"] == kind]

  def _wait(self, kind: str, count: int = 1):
    """Returns the event of this kind that comes as number `count`."""
    with self.news:
      self.assertTrue(
          self.news.wait_for(lambda: len(self._all(kind)) >= count, 20),
          [e["type"] for e in self.sent],
      )
    return self._all(kind)[count - 1]

  def _update(self, session=None, transcription="ear", **vad):
    self.session.receive({
        "type": "session.update",
        "session": {
            "instructions": "Be brief.",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": transcription and {"model": transcription},
                    "turn_detection": {"type": "server_vad", **vad},
                },
                "output": {"voice": "default"},
            },
        } | (session or {}),
    })

  def _hear(self, *sounds):
    for sound in sounds:
      audio = base64.b64encode(sound).decode()
      self.session.receive(
          {"type": "input_audio_buffer.append", "audio": audio}
      )

  def _write(self, text, role="user", kind="input_text", **event):
    content = [{"type": kind, "text": text}]
    item = {"type": "message", "role": role, "content": content}
    self.session.receive(
        {"type": "conversation.item.create", "item": item, **event}
    )

  def _ask_for_answer(self, **response):
    self.session.receive({"type": "response.create", "response": response})

  def _talk(self, number: int = -1):
    """Returns the messages of a request for an answer, but the system's."""
    asked = [r for api, r in self.asked if api == runners.CHAT_COMPLETIONS]
    return [m for m in asked[number]["messages"] if m["role"] != "system"]

  def test_a_client_that_asks_for_each_answer(self):
    self._update(create_response=False, interrupt_response=False)
    self._hear(_SILENCE, _WORD, _SILENCE)
    heard = self._wait("conversation.item.input_audio_transcription.completed")
    self.assertEqual(heard["transcript"], "Hello")
    self._write("It rains.", role="system")
    self._ask_for_answer(metadata={"input_item_id": heard["item_id"]})

    done = self._wait("response.done")["response"]

    self.assertEqual(done["status"], "completed")
    self.assertEqual(done["metadata"], {"input_item_id": heard["item_id"]})
    self.assertEqual(
        self._wait("response.output_audio_transcript.done")["transcript"],
        "Good day",
    )
    sounds = [
        base64.b64decode(e["delta"])
        for e in self._all("response.output_audio.delta")
    ]
    self.assertEqual(b"".join(sounds), b"\1\0" * 30000)
    self.assertLen(sounds, 3)
    api, request = self.asked[-1]
    self.assertEqual(api, runners.CHAT_COMPLETIONS)
    self.assertEqual(request["audio"], {"voice": "default"})
    system, user = request["messages"]
    self.assertEqual(system["content"], "Be brief.\n\nIt rains.")
    self.assertEqual(user["content"][0]["type"], "input_audio")
    kinds = [e["type"] for e in self.sent]
    for earlier, later in (
        ("input_audio_buffer.speech_started", "input_audio_buffer.committed"),
        ("response.created", "response.output_audio.delta"),
        ("response.output_audio.delta", "response.output_audio.done"),
    ):
      self.assertLess(kinds.index(earlier), kinds.index(later))

  def test_earlier_turns_are_text(self):
    for transcription in ("ear", None):  # Also if the client wants none.
      with self.subTest(transcription=transcription):
        self.sent.clear()
        self.session = self._new_session(lambda _: self._ask)
        self._update(transcription=transcription)
        self._hear(_WORD, _SILENCE)
        self._wait("response.done")
        self._hear(_WORD, _SILENCE)
        self._wait("response.done", 2)

        talk = self._talk()
        self.assertEqual(
            talk[:2],
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Good day"},
            ],
        )
        self.assertEqual(talk[2]["content"][0]["type"], "input_audio")
        self.assertEqual(
            transcription is None,
            not self._all(
                "conversation.item.input_audio_transcription.completed"
            ),
        )

  def test_the_answer_comes_before_the_transcript(self):
    self._update()
    self._hear(_WORD, _SILENCE)
    self._wait("conversation.item.input_audio_transcription.completed")
    self.assertEqual(
        [api for api, _ in self.asked],
        [runners.CHAT_COMPLETIONS, runners.AUDIO_TRANSCRIPTIONS],
    )

  def test_without_a_model_for_transcripts(self):
    self.session = self._new_session(lambda _: None)
    self._update()
    self._hear(_WORD, _SILENCE)
    failed = self._wait("conversation.item.input_audio_transcription.failed")
    self.assertIn("No model", failed["error"]["message"])
    self._wait("response.done")
    self._hear(_WORD, _SILENCE)
    self._wait("response.done", 2)
    talk = self._talk()
    self.assertIn("not written down", talk[0]["content"])
    self.assertEqual([m["role"] for m in talk], ["user", "assistant", "user"])

  def test_a_pause_in_a_sentence_does_not_lose_its_start(self):
    self._update(create_response=False, transcription=None)
    self._hear(_WORD, _SILENCE, _WORD, _SILENCE)
    self._write("And look at this.")
    self._ask_for_answer()
    self._wait("response.done")
    (user,) = self._talk()
    sound, text = user["content"]
    pcm = base64.b64decode(sound["input_audio"]["data"])[44:]
    self.assertEqual(pcm.count(_WORD), 2)
    self.assertEqual(text["text"], "And look at this.")
    items = self.session._items  # pylint: disable=protected-access
    self.assertFalse(any(item.pcm for item in items))  # It is not needed.

  def test_a_pause_after_the_answer_has_started(self):
    self.session = self._new_session(lambda _: None)
    self._update(transcription=None)
    self.go_on.clear()
    self._hear(_WORD, _SILENCE)
    self._wait("response.output_audio.delta")
    self._hear(_sound(7000, 400), _SILENCE)
    self.go_on.set()
    self._wait("response.done", 2)
    (answer, user) = self._talk()
    self.assertEqual(answer, {"role": "assistant", "content": "Good "})
    pcm = base64.b64decode(user["content"][0]["input_audio"]["data"])
    self.assertEqual(pcm.count(_WORD), 1)
    self.assertEqual(pcm.count(_sound(7000, 400)), 1)

  def test_speaking_stops_the_answer(self):
    for interrupt in (True, False):
      with self.subTest(interrupt=interrupt):
        self.sent.clear()
        self.session = self._new_session(lambda _: self._ask)
        self._update(interrupt_response=interrupt)
        self.go_on.clear()
        self._hear(_WORD, _SILENCE)
        sound = self._wait("response.output_audio.delta", 3)
        self._hear(_WORD)
        self.session.receive({
            "type": "conversation.item.truncate",
            "item_id": sound["item_id"],
            "content_index": 0,
            "audio_end_ms": 500,
        })
        if not interrupt:  # Then only the end of the utterance stops it.
          self._hear(_SILENCE)
        self.go_on.set()
        self.assertEqual(
            self._wait("response.done")["response"]["status"], "cancelled"
        )
        if interrupt:
          self._hear(_SILENCE)
        self.assertEqual(
            self._wait("response.done", 2)["response"]["status"], "completed"
        )
        self.assertEqual(
            self._talk()[1], {"role": "assistant", "content": "Go"}
        )
    self.session.close()
    self.thread.join()
    self.assertLen(self.asked, self.closed)

  def test_what_comes_after_a_cut_was_not_heard_either(self):
    self._update(interrupt_response=False)
    self.go_on.clear()
    self._hear(_WORD, _SILENCE)
    item_id = self._wait("response.output_audio.delta", 3)["item_id"]
    cut = {
        "type": "conversation.item.truncate",
        "item_id": item_id,
        "content_index": 0,
        "audio_end_ms": 1000,
    }
    self.session.receive(cut)
    self.session.receive(cut)  # A second time changes nothing.
    self.go_on.set()
    self._wait("response.done")
    self._hear(_WORD, _SILENCE)
    self._wait("response.done", 2)
    self.assertEqual(self._talk()[1]["content"], "Good")

  def test_a_cough_does_not_stop_an_answer(self):
    self._update()
    self.go_on.clear()
    self._hear(_WORD, _SILENCE)
    self._wait("response.output_audio.delta")
    self._hear(_sound(9000, 160), _SILENCE)
    self.go_on.set()
    response = self._wait("response.done")["response"]
    self.assertEqual(response["status"], "completed")
    self.assertLen(self._all("input_audio_buffer.speech_started"), 1)

  def test_a_client_can_ask_again_while_an_answer_is_stopped(self):
    for stop in (
        lambda: self.session.receive({"type": "response.cancel"}),
        lambda: self._hear(_WORD, _SILENCE),
    ):
      self.sent.clear()
      self.session = self._new_session(lambda _: self._ask)
      self._update(create_response=False)
      self.go_on.clear()
      self._write("Hi")
      self._ask_for_answer()
      self._wait("response.output_audio.delta")
      stop()
      self._write("Hello?")
      self._ask_for_answer()
      self.go_on.set()
      self._wait("response.done", 2)
      self.assertEqual(
          [e["response"]["status"] for e in self._all("response.done")],
          ["cancelled", "completed"],
      )

  def test_a_long_conversation_goes_on_without_its_start(self):
    self._update(create_response=False, transcription=None)
    self._write("Rule", role="system")
    for i in range(1200):
      self._write(f"<{i}>")
    self._ask_for_answer()
    self._wait("response.done")
    texts = [part["text"] for part in self._talk()[0]["content"]]
    self.assertBetween(len(texts), 900, 1000)
    self.assertEqual(texts[-1], "<1199>")
    self.assertIn("Rule", self.asked[-1][1]["messages"][0]["content"])
    for _ in range(30):  # Each has a minute of sound.
      part = {"type": "input_audio", "audio": "AAAA" * (48000 * 60 // 3)}
      item = {"type": "message", "role": "user", "content": [part]}
      self.session.receive({"type": "conversation.item.create", "item": item})
    items = self.session._items  # pylint: disable=protected-access
    self.assertLess(sum(len(item.pcm) for item in items), 5 * 60 * 48000)

  def test_the_worker_survives_what_it_cannot_send(self):
    self.failed = False

    def send(event):
      if event["type"] == "response.created" and not self.failed:
        self.failed = True
        raise RecursionError
      self._send(event)

    self.session = realtime_api.Session("omni", self._ask, lambda _: None, send)
    thread = threading.Thread(target=self.session.run)
    thread.start()
    self.addCleanup(thread.join)
    self.addCleanup(self.session.close)
    self._write("Hi")
    self._ask_for_answer()
    self._wait("error")
    self._ask_for_answer()
    self._wait("response.done")

  def test_answers_that_have_not_started_can_be_cancelled(self):
    self._update()
    self.go_on.clear()
    self._hear(_WORD, _SILENCE)
    self._wait("response.output_audio.delta")
    for _ in range(3):
      self._hear(_WORD, _SILENCE)
    self.go_on.set()
    self._wait("response.done", 4)
    self.assertEqual(
        [e["response"]["status"] for e in self._all("response.done")],
        ["cancelled"] * 3 + ["completed"],
    )
    pcm = base64.b64decode(
        self._talk()[-1]["content"][0]["input_audio"]["data"]
    )
    self.assertGreaterEqual(pcm.count(_WORD), 3)

  def test_a_client_can_cancel_and_delete(self):
    self._update(create_response=False)
    self._hear(_WORD, _SILENCE)
    item = self._wait("input_audio_buffer.committed")["item_id"]
    self.go_on.clear()
    self._ask_for_answer()
    response = self._wait("response.created")["response"]["id"]
    answer = self._wait("response.output_audio.delta")["item_id"]
    with self.assertRaisesRegex(ValueError, "answer already"):
      self._ask_for_answer()
    self.session.receive({"type": "response.cancel", "response_id": "other"})
    self.session.receive({"type": "response.cancel", "response_id": response})
    for item_id in (item, answer):  # Also while it runs.
      self.session.receive(
          {"type": "conversation.item.delete", "item_id": item_id}
      )
    self.go_on.set()
    self.assertEqual(
        self._wait("response.done")["response"]["status"], "cancelled"
    )
    self._ask_for_answer()
    failed = self._wait("response.done", 2)["response"]
    self.assertEqual(failed["status"], "failed")

  def test_a_client_that_says_when_an_utterance_ends(self):
    self.session.receive({
        "type": "session.update",
        "session": {
            "audio": {"input": {"turn_detection": None, "transcription": None}}
        },
    })
    self._hear(_WORD)
    self.session.receive({"type": "input_audio_buffer.clear"})
    self._wait("input_audio_buffer.cleared")
    with self.assertRaisesRegex(ValueError, "no sound"):
      self.session.receive({"type": "input_audio_buffer.commit"})
    self._hear(_WORD, _WORD)
    self.session.receive({"type": "input_audio_buffer.commit"})
    self._ask_for_answer()
    self._wait("response.done")

    self.assertLen(self._all("response.created"), 1)
    (user,) = self._talk()
    sound = user["content"][0]["input_audio"]["data"]
    self.assertLen(base64.b64decode(sound), 44 + 2 * len(_WORD))
    with self.assertRaisesRegex(ValueError, "longer than a minute"):
      self._hear(bytes(48000 * 61))

  def test_a_commit_with_voice_activity(self):
    self._update(create_response=False)
    self._hear(_SILENCE)
    with self.assertRaisesRegex(ValueError, "no sound"):
      self.session.receive({"type": "input_audio_buffer.commit"})
    self._hear(_WORD)
    self.session.receive({"type": "input_audio_buffer.commit"})
    self._wait("conversation.item.input_audio_transcription.completed")

  def test_settings_can_change_while_the_user_speaks(self):
    self._update()
    self._hear(_WORD)
    self._update({"instructions": "Be long."})
    for wrong in ({"threshold": 2}, {"silence_duration_ms": 1e12}):
      with self.assertRaises(ValueError):
        self._update({"instructions": "Be wrong."}, **wrong)
    self._hear(_SILENCE)
    self._wait("response.done")
    self.assertLen(self._all("input_audio_buffer.speech_started"), 1)
    self.assertEqual(
        self.asked[0][1]["messages"][0]["content"], "Be long."
    )

  def test_an_answer_that_was_not_heard_to_its_end(self):
    self._update(create_response=False, transcription=None)
    self.words = ["0123456789" * 10, ""]  # Takes 6.5 s to say.
    self.go_on.clear()
    self._write("Count.")
    self._ask_for_answer()
    item_id = self._wait("response.output_audio.delta", 3)["item_id"]
    self.session.receive({
        "type": "conversation.item.truncate",
        "item_id": item_id,
        "audio_end_ms": 650,  # Of 1250 that are there so far.
    })
    self.go_on.set()
    self._wait("response.done")
    self._write("Go on.")
    self._ask_for_answer()
    self._wait("response.done", 2)
    self.assertEqual(self._talk()[1]["content"], "0123456789")

  def test_messages_of_the_client(self):
    self._update(create_response=False, transcription=None)
    self._write("2")
    first = self._wait("conversation.item.added")["item"]["id"]
    self._write("3", role="assistant", kind="output_text")
    self._write("1", previous_item_id="root")
    self._write("2b", previous_item_id=first)
    sound = base64.b64encode(_WORD).decode()
    self.session.receive({
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_audio", "audio": sound}],
        },
    })
    self._ask_for_answer(
        instructions="Sing.", audio={"output": {"voice": "other"}}
    )
    self._wait("response.done")
    request = next(r for a, r in self.asked if a == runners.CHAT_COMPLETIONS)
    self.assertEqual(request["audio"], {"voice": "other"})
    self.assertEqual(request["messages"][0]["content"], "Sing.")
    talk = self._talk()
    self.assertEqual(talk[0], {"role": "user", "content": "1\n2\n2b"})
    self.assertEqual(talk[1], {"role": "assistant", "content": "3"})
    self.assertEqual(talk[2]["content"][0]["type"], "input_audio")

  def test_failures_of_the_model(self):
    self._update()
    for number, failure in enumerate(
        (runners.Error("gone"), ValueError("wrong"), OSError("no program")), 1
    ):
      self.failure = failure
      self._hear(_WORD, _SILENCE)
      self._wait(
          "conversation.item.input_audio_transcription.failed", number
      )
      response = self._wait("response.done", number)["response"]
      self.assertEqual(response["status"], "failed")
      self.assertEqual(
          response["status_details"]["error"]["message"], str(failure)
      )
    self.failure = None
    self._hear(_WORD, _SILENCE)
    response = self._wait("response.done", 4)["response"]
    self.assertEqual(response["status"], "completed")

  def test_nothing_is_done_for_a_client_that_has_left(self):
    self._update(create_response=False)
    self.go_on.clear()
    self._write("Hi")
    self._ask_for_answer()
    self._wait("response.output_audio.delta")
    self._hear(*[_WORD, _SILENCE] * 5)
    self.session.close()
    self.go_on.set()
    self.thread.join()
    self.assertLen(self.asked, 1)

  def test_wrong_events(self):
    server_vad = {"type": "server_vad"}
    update = lambda **sound: {
        "type": "session.update",
        "session": {"audio": {"input": sound}},
    }
    create = lambda **item: {
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user"} | item,
    }
    truncate = lambda end: {
        "type": "conversation.item.truncate",
        "item_id": "x",
        "audio_end_ms": end,
    }
    for event in (
        [],
        {"type": "nonsense"},
        {"type": "input_audio_buffer.append", "audio": "?"},
        {"type": "input_audio_buffer.append", "audio": "AAAA"},  # 3 bytes.
        {"type": "input_audio_buffer.append", "audio": 5},
        {"type": "session.update", "session": {"instructions": 5}},
        {"type": "session.update", "session": {"output_modalities": ["text"]}},
        update(format={"type": "audio/pcmu"}),
        update(turn_detection={"type": "magic"}),
        update(turn_detection=server_vad | {"create_response": 1}),
        *(
            update(turn_detection=server_vad | {"silence_duration_ms": value})
            for value in ("x", -1, 1e11, float("inf"), float("nan"), True)
        ),
        update(turn_detection=server_vad | {"threshold": "x"}),
        create(type="function_call"),
        create(role="tool"),
        create(content=[{"type": "input_image"}]),
        create(content=["Hi"]),
        create() | {"previous_item_id": "nobody"},
        truncate("9" * 50),
        truncate(-1),
        {"type": "response.create", "response": {"metadata": {"a": [[]]}}},
        create(content=[{"type": "input_text", "text": "x" * 1000001}]),
        truncate(10**400),
        {"type": "response.create", "response": "x"},
        {"type": "response.create", "response": {"conversation": "none"}},
        {"type": "response.create", "response": {"input": []}},
        {"type": "response.create", "response": {"instructions": {"a": 1}}},
    ):
      with self.subTest(event), self.assertRaises(ValueError):
        self.session.receive(event)
    self._write("Hi")
    self._ask_for_answer()  # It still works.
    self.assertEqual(
        self._wait("response.done")["response"]["status"], "completed"
    )


if __name__ == "__main__":
  absltest.main()
