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

"""Conversations by voice, as in the Realtime API of OpenAI.

The client sends the sound of its microphone all the time. The model hears each
utterance itself and answers with its own voice. Both can be interrupted.

This is the part of the API that voice apps use: sound in and out as 24 kHz PCM,
turns by voice activity or by the client, and transcripts. Tools and settings
that it does not know are ignored. Requests that it cannot do are a ValueError.
"""

from __future__ import annotations

import array
import base64
from collections.abc import Callable, Iterator, Mapping
import contextlib
import dataclasses
import functools
import io
import itertools
import math
import queue
import sys
import threading
from typing import Any
import wave

from litert_cli import runners

RATE = 24000
_FRAME = RATE // 50  # 20 ms.
# Somebody speaks if so many of the last frames are loud. A cough is shorter.
_LOUD, _RECENT = 10, 16
_MAX_FRAMES = 30 * 50  # Longer utterances are cut.
_MAX_SOUND = 60 * RATE * 2  # Bytes that the model hears at once, a minute.
_MAX_DELTA = RATE  # Bytes in an event, half a second.
_MAX_ITEMS = 1000
_MAX_TEXT = 1000000
_MAX_BYTES = 4 * _MAX_SOUND  # Of all items. The oldest are forgotten.
_MAX_JOBS = 100
_NOT_WRITTEN = "(The user said something that was not written down.)"

Ask = Callable[[str, Mapping[str, Any]], Iterator[Mapping[str, Any]]]


def _field(
    fields: Mapping[str, Any], name: str, kind: type[Any], default: Any = None
) -> Any:
  """Returns a field of the client, or the default if it is missing or null."""
  value = fields.get(name)
  if value is None:
    return default
  # JSON has one kind of number, but True is no number.
  kinds = (int, float) if kind is float else kind
  if not isinstance(value, kinds) or isinstance(value, bool) != (kind is bool):
    raise ValueError(f"{name} is wrong.")
  return value


def _number(
    fields: Mapping[str, Any], name: str, default: float, most: float
) -> float:
  value = _field(fields, name, float, default)
  if not 0 <= value <= most:
    raise ValueError(f"{name} can only be from 0 to {most}.")
  return value


def _pcm(text: str) -> bytes:
  """Returns the sound in an event."""
  pcm = base64.b64decode(text, validate=True)
  if len(pcm) % 2:
    raise ValueError("The sound is not 16-bit PCM.")
  return pcm


def _loudness(frame: bytes) -> float:
  """Returns the level of 16-bit PCM, from 0 to 1."""
  samples = array.array("h", frame)
  if sys.byteorder == "big":
    samples.byteswap()
  return math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768


def _wav(pcm: bytes) -> bytes:
  file = io.BytesIO()
  with wave.open(file, "wb") as f:
    f.setparams((1, 2, RATE, 0, "NONE", ""))
    f.writeframes(pcm)
  return file.getvalue()


class Ear:
  """Finds the utterances in the sound of a microphone by their loudness."""

  def __init__(self, threshold: float, silence_ms: float, padding_ms: float):
    """Makes an ear.

    Args:
      threshold: How loud speech is, from 0 to 1. 0.5 fits most microphones.
      silence_ms: The silence that ends an utterance.
      padding_ms: The sound before an utterance that belongs to it.
    """
    self._threshold = threshold * 0.02
    self._silence = max(int(silence_ms) // 20, 1)
    self._padding = int(padding_ms) // 20
    self._noise = 0.002
    self._rest = b""
    self._frames: list[bytes] = []
    self._levels: list[float] = []
    self._quiet = 0  # Frames since the last loud one.
    self.speaking = False
    self.frames_heard = 0

  def feed(self, pcm: bytes) -> Iterator[bytes | None]:
    """Yields None when somebody starts to speak, and then the utterance.

    Args:
      pcm: What comes next from the microphone.
    """
    data = self._rest + pcm
    end = len(data) - len(data) % (2 * _FRAME)
    self._rest = data[end:]
    for i in range(0, end, 2 * _FRAME):
      yield from self._hear(data[i : i + 2 * _FRAME])

  def flush(self) -> bytes:
    """Returns what was heard and not yielded yet, and forgets it."""
    pcm = b"".join(self._frames)
    self.clear()
    return pcm

  def clear(self) -> None:
    """Forgets what was heard and not yielded yet."""
    self._frames, self._levels, self.speaking = [], [], False

  def _hear(self, frame: bytes) -> Iterator[bytes | None]:
    """Takes one frame."""
    self.frames_heard += 1
    level = _loudness(frame)
    limit = max(self._threshold, 3 * self._noise)
    self._frames.append(frame)
    self._levels.append(level)
    if self.speaking:
      # The end of a word is quieter than its start.
      self._quiet = 0 if level > limit / 2 else self._quiet + 1
      is_long = len(self._frames) >= _MAX_FRAMES
      if is_long:  # Speech has gaps. Without them, the room is loud now.
        self._noise = sorted(self._levels)[len(self._levels) // 10]
      if is_long or self._quiet >= self._silence:
        yield self.flush()
      return
    self._noise += (level - self._noise) * (0.05 if level < limit else 0.005)
    self._levels = self._levels[-_RECENT:]
    if sum(x > limit for x in self._levels) >= _LOUD:
      self.speaking = True
      self._quiet = 0
      yield None
    else:
      self._frames = self._frames[-(self._padding + _RECENT) :]


def _seconds(text: str) -> float:
  """Returns about how long it takes to say a text."""
  return sum(0.2 if c > "\u2e80" else 0.065 for c in text)


@dataclasses.dataclass(eq=False)
class _Item:
  """A message of the conversation."""

  id: str
  role: str
  text: str = ""
  pcm: bytes = b""  # What the user said, until it is answered.
  size: int = 0  # Bytes of sound of an answer.
  is_done: bool = False  # Whether all of the answer is there.
  is_cut: bool = False  # Whether the user did not hear all of an answer.


class Session:
  """One conversation.

  `receive` is called for each event of the client and never waits for the
  model, which works in the thread that calls `run`.
  """

  def __init__(
      self,
      model: str,
      ask: Ask,
      transcribe: Callable[[str], Ask | None],
      send: Callable[[Mapping[str, Any]], None],
  ):
    """Starts a conversation.

    Args:
      model: The name of the model.
      ask: Asks the model.
      transcribe: Returns what asks a model for transcripts by its name, if
        there is one.
      send: Sends an event to the client. Called from two threads.
    """
    self._model = model
    self._ask = ask
    self._transcribe = transcribe
    self._send_event = send
    self._ids = itertools.count(1)
    self._lock = threading.Lock()  # Guards the next four.
    self._items: list[_Item] = []
    self._responses: list[str] = []  # Those to come and the one that runs.
    self._cancelled: set[str] = set()
    self._closed = False
    self._jobs: queue.SimpleQueue[Callable[[], None] | None] = (
        queue.SimpleQueue()
    )
    self._instructions = ""
    self._voice: str | None = None
    # The model only hears the last utterance. For the others it needs a text,
    # also if the client does not.
    self._transcriber = transcribe("")
    self._transcription: Mapping[str, Any] | None = None
    self._vad: Mapping[str, Any] | None = {"type": "server_vad"}
    self._ear = self._new_ear(self._vad)
    self._held = bytearray()  # Sound without voice activity detection.
    self._utterance = ""
    self._send("session.created", session=self._session())

  def run(self) -> None:
    """Lets the model hear and answer until `close`."""
    while (job := self._jobs.get()) and not self._closed:
      try:
        job()
      except Exception as e:  # pylint: disable=broad-exception-caught
        self._send("error", error={"type": "server_error", "message": repr(e)})

  def close(self) -> None:
    """Ends the conversation. Nobody waits for what is left to do."""
    with self._lock:
      self._closed = True
      self._cancelled.update(self._responses)
    self._jobs.put(None)

  def receive(self, event: Any) -> None:
    """Takes an event of the client. Raises ValueError if it is wrong."""
    if not isinstance(event, dict):
      raise ValueError("An event is a JSON object.")
    kind = event.get("type")
    if kind == "input_audio_buffer.append":
      self._hear(_pcm(_field(event, "audio", str, "")))
    elif kind == "session.update":
      self._update(_field(event, "session", dict, {}))
    elif kind == "input_audio_buffer.commit":
      self._commit_by_client()
    elif kind == "input_audio_buffer.clear":
      self._ear.clear()
      self._held.clear()
      self._send("input_audio_buffer.cleared")
    elif kind == "conversation.item.create":
      self._create(event)
    elif kind == "conversation.item.delete":
      item_id = _field(event, "item_id", str, "")
      with self._lock:
        self._items = [i for i in self._items if i.id != item_id]
      self._send("conversation.item.deleted", item_id=item_id)
    elif kind == "conversation.item.truncate":
      self._truncate(event)
    elif kind == "response.create":
      with self._lock:
        if not self._cancelled.issuperset(self._responses):
          raise ValueError("There is an answer already.")
      self._respond(_field(event, "response", dict, {}))
    elif kind == "response.cancel":
      wanted = _field(event, "response_id", str)
      with self._lock:
        self._cancelled.update(
            r for r in self._responses if wanted in (None, r)
        )
    else:
      raise ValueError(f"There is no event {kind!r}.")

  def _send(self, kind: str, **fields: Any) -> None:
    event_id = f"event_{next(self._ids)}"
    self._send_event({"type": kind, "event_id": event_id, **fields})

  def _new_id(self, kind: str) -> str:
    return f"{kind}_{next(self._ids)}"

  def _session(self) -> dict[str, Any]:
    """Returns the settings as the client sees them."""
    sound = {"type": "audio/pcm", "rate": RATE}
    return {
        "type": "realtime",
        "model": self._model,
        "output_modalities": ["audio"],
        "instructions": self._instructions,
        "audio": {
            "input": {
                "format": sound,
                "turn_detection": self._vad,
                "transcription": self._transcription,
            },
            "output": {"format": sound, "voice": self._voice},
        },
    }

  def _new_ear(self, vad: Mapping[str, Any] | None) -> Ear:
    vad = vad or {}
    return Ear(
        _number(vad, "threshold", 0.5, 1),
        _number(vad, "silence_duration_ms", 500, 10000),
        _number(vad, "prefix_padding_ms", 300, 10000),
    )

  def _update(self, session: Mapping[str, Any]) -> None:
    """Changes the settings, or none if one is wrong."""
    audio = _field(session, "audio", dict, {})
    sound_in = _field(audio, "input", dict, {})
    sound_out = _field(audio, "output", dict, {})
    for sound in (sound_in, sound_out):
      form = _field(sound, "format", dict)
      if form and (form.get("type"), form.get("rate", RATE)) != (
          "audio/pcm",
          RATE,
      ):
        raise ValueError("Sound can only be audio/pcm with a rate of 24000.")
    _check_modalities(session)
    vad, ear = self._vad, self._ear
    if "turn_detection" in sound_in:
      vad = _field(sound_in, "turn_detection", dict)
      if vad and vad.get("type") not in ("server_vad", "semantic_vad"):
        raise ValueError("turn_detection can only be server_vad.")
      for name in ("create_response", "interrupt_response"):
        _field(vad or {}, name, bool)
      if vad != self._vad:  # Or an utterance would get lost.
        ear = self._new_ear(vad)
        self._held.clear()
    transcription, transcriber = self._transcription, self._transcriber
    if "transcription" in sound_in:
      transcription = _field(sound_in, "transcription", dict)
      name = _field(transcription or {}, "model", str, "")
      transcriber = self._transcribe(name)
    instructions = _field(session, "instructions", str, self._instructions)
    self._voice = _field(sound_out, "voice", str, self._voice)
    self._instructions = instructions
    self._vad, self._ear = vad, ear
    self._transcription, self._transcriber = transcription, transcriber
    self._send("session.updated", session=self._session())

  def _hear(self, pcm: bytes) -> None:
    """Takes sound of the microphone."""
    if self._vad is None:  # The client says when an utterance ends.
      if len(self._held) + len(pcm) > _MAX_SOUND:
        raise ValueError("The utterance is longer than a minute.")
      self._held += pcm
      return
    for utterance in self._ear.feed(pcm):
      now = self._ear.frames_heard * 20
      if utterance is None:
        self._utterance = self._new_id("item")
        if _field(self._vad, "interrupt_response", bool, True):
          self._interrupt()
        self._send(
            "input_audio_buffer.speech_started",
            item_id=self._utterance,
            audio_start_ms=now,
        )
        continue
      item_id = self._utterance
      self._send(
          "input_audio_buffer.speech_stopped", item_id=item_id, audio_end_ms=now
      )
      self._commit(item_id, utterance)
      if _field(self._vad, "create_response", bool, True):
        self._respond({})
      self._write_down_later(item_id, utterance)

  def _interrupt(self) -> None:
    with self._lock:
      self._cancelled.update(self._responses)

  def _commit_by_client(self) -> None:
    """Ends an utterance. The client also asks for the answer."""
    if self._vad is None:
      pcm = bytes(self._held)
      self._held.clear()
      item_id = self._new_id("item")
    else:
      pcm = self._ear.flush() if self._ear.speaking else b""
      item_id = self._utterance
    if not pcm:
      raise ValueError("There is no sound to commit.")
    self._commit(item_id, pcm)
    self._write_down_later(item_id, pcm)

  def _commit(self, item_id: str, pcm: bytes) -> None:
    """Makes an utterance a message."""
    self._add(_Item(item_id, "user", pcm=pcm))
    # There is one model for all, and an answer that runs keeps it busy. So stop
    # it, also if the client does not want that before it has the transcript.
    self._interrupt()
    self._send("input_audio_buffer.committed", item_id=item_id)

  def _add(self, item: _Item, after: str | None = None) -> None:
    """Puts a message behind the one with the ID `after`, or at the end."""
    if len(item.text) > _MAX_TEXT:
      raise ValueError("The text is too long.")
    with self._lock:
      ids = [i.id for i in self._items]
      if item.id in ids:
        raise ValueError(f"There is an item {item.id!r} already.")
      if after not in (None, "root", *ids):
        raise ValueError(f"There is no item {after!r}.")
      place = len(ids)
      if after is not None:
        place = 0 if after == "root" else ids.index(after) + 1
      self._items.insert(place, item)
      # A long conversation goes on without its start.
      talk = [i for i in self._items if i.role != "system" and i is not item]
      size = sum(len(i.text) + len(i.pcm) for i in self._items)
      while talk and (len(self._items) > _MAX_ITEMS or size > _MAX_BYTES):
        oldest = talk.pop(0)
        self._items.remove(oldest)
        size -= len(oldest.text) + len(oldest.pcm)

  def _write_down_later(self, item_id: str, pcm: bytes) -> None:
    if self._transcriber or self._transcription:
      if self._jobs.qsize() >= _MAX_JOBS:
        raise ValueError("There is too much to do. Wait for the answers.")
      job = functools.partial(
          self._write_down,
          item_id,
          pcm,
          self._transcriber,
          self._transcription is not None,
      )
      self._jobs.put(job)

  def _write_down(
      self, item_id: str, pcm: bytes, transcriber: Ask | None, wanted: bool
  ) -> None:
    """Gives a message of the user its text, and sends that if it is wanted."""
    text = ""
    try:
      if not transcriber:
        raise ValueError("No model on this server makes transcripts.")
      with contextlib.closing(
          transcriber(runners.AUDIO_TRANSCRIPTIONS, {"file": _wav(pcm)})
      ) as answer:
        for piece in answer:
          if self._closed:
            return
          text += piece["text"]
    except Exception as e:  # pylint: disable=broad-exception-caught
      if wanted:
        self._send(
            "conversation.item.input_audio_transcription.failed",
            item_id=item_id,
            content_index=0,
            error={"type": "server_error", "message": str(e) or repr(e)},
        )
      return
    with self._lock:
      for item in self._items:
        if item.id == item_id:
          item.text = text.strip()
    if wanted:
      self._send(
          "conversation.item.input_audio_transcription.completed",
          item_id=item_id,
          content_index=0,
          transcript=text.strip(),
      )

  def _create(self, event: Mapping[str, Any]) -> None:
    """Adds a message of the client."""
    item = _field(event, "item", dict, {})
    if item.get("type") != "message":
      raise ValueError("An item can only be a message.")
    if item.get("role") not in ("system", "user", "assistant"):
      raise ValueError(f"There is no role {item.get('role')!r}.")
    new = _Item(
        _field(item, "id", str) or self._new_id("item"), item["role"]
    )
    for part in _field(item, "content", list, []):
      kind = part.get("type") if isinstance(part, dict) else None
      if kind in ("input_text", "output_text", "text"):
        new.text += _field(part, "text", str, "")
      elif kind == "output_audio":
        new.text += _field(part, "transcript", str, "")
      elif kind == "input_audio" and new.role == "user":
        new.pcm += _pcm(_field(part, "audio", str, ""))
        new.text += _field(part, "transcript", str, "")
      else:
        raise ValueError(f"A message has no part {kind!r}.")
    if len(new.pcm) > _MAX_SOUND:
      raise ValueError("The sound is longer than a minute.")
    self._add(new, _field(event, "previous_item_id", str))
    self._send("conversation.item.added", item={**item, "id": new.id})
    if new.pcm and not new.text:
      self._write_down_later(new.id, new.pcm)

  def _truncate(self, event: Mapping[str, Any]) -> None:
    """Forgets what the user did not hear of an answer."""
    item_id = _field(event, "item_id", str, "")
    end_ms = _number(event, "audio_end_ms", 0, 1e9)
    heard = int(end_ms * RATE / 1000) * 2
    with self._lock:
      for item in self._items:
        if item.id == item_id and item.role == "assistant" and item.text:
          size = item.size
          if not item.is_done:  # The text comes before its sound.
            size = max(size, int(_seconds(item.text) * RATE) * 2)
          if heard < size:
            item.text = item.text[: len(item.text) * heard // size]
            item.size = heard
          item.is_cut = True  # What is still to come is not heard either.
    self._send(
        "conversation.item.truncated",
        item_id=item_id,
        content_index=0,
        audio_end_ms=end_ms,
    )

  def _respond(self, fields: Mapping[str, Any]) -> None:
    """Lets the model answer when it has the time."""
    for name, usual in (("conversation", "auto"), ("input", None)):
      if fields.get(name) not in (None, usual):
        raise ValueError(f"{name} can only be {usual!r}.")
    _check_modalities(fields)
    metadata = _field(fields, "metadata", dict)
    if not all(isinstance(value, str) for value in (metadata or {}).values()):
      raise ValueError("metadata can only have texts.")
    output = _field(_field(fields, "audio", dict, {}), "output", dict, {})
    voice = _field(output, "voice", str, self._voice)
    instructions = _field(fields, "instructions", str, self._instructions)
    response = self._new_id("resp")
    item = _Item(self._new_id("item"), "assistant")
    self._add(item)
    with self._lock:
      self._responses.append(response)
    about = {
        "id": response,
        "object": "realtime.response",
        "metadata": metadata,
    }

    def job() -> None:
      try:
        self._answer(item, about, instructions, voice)
      finally:  # Or no other answer could start.
        self._forget_response(response)

    self._jobs.put(job)

  def _messages(
      self, instructions: str, answer: _Item
  ) -> list[dict[str, Any]]:
    """Returns what comes before an answer, as in the chat API."""
    with self._lock:
      place = next(
          (n for n, i in enumerate(self._items) if i is answer),
          len(self._items),
      )
      items = [
          dataclasses.replace(i)
          for i in self._items[:place]
          if i.role != "assistant" or i.text
      ]
    system = [instructions, *(i.text for i in items if i.role == "system")]
    talk = [i for i in items if i.role != "system"]
    last = len(talk)  # Where the user started to speak since the last answer.
    while last and talk[last - 1].role == "user":
      last -= 1
    if last == len(talk):
      raise ValueError("There is nothing to answer.")
    turns: list[dict[str, Any]] = []
    sounds: list[bytes] = []
    for item in talk[:last]:
      if item.pcm and not item.text:  # Its answer was cut off.
        sounds.append(item.pcm)
        continue
      text = item.text or _NOT_WRITTEN
      if turns and turns[-1]["role"] == item.role:
        turns[-1]["content"] += f"\n{text}"
      else:
        turns.append({"role": item.role, "content": text})
    # The model can hear one sound. So join what a pause has split.
    parts: list[dict[str, Any]] = []
    place = 0
    for item in talk[last:]:
      if item.pcm:
        sounds.append(item.pcm)
        place = len(parts)
      else:
        parts.append({"type": "text", "text": item.text or _NOT_WRITTEN})
    if sounds:
      sound = _wav(b"".join(sounds)[-_MAX_SOUND:])
      data = base64.b64encode(sound).decode("ascii")
      parts.insert(
          place,
          {
              "type": "input_audio",
              "input_audio": {"data": data, "format": "wav"},
          },
      )
    turns.append({"role": "user", "content": parts})
    text = "\n\n".join(filter(None, system))
    return ([{"role": "system", "content": text}] if text else []) + turns

  def _answer(
      self,
      item: _Item,
      about: Mapping[str, Any],
      instructions: str,
      voice: str | None,
  ) -> None:
    """Sends an answer as sound and text."""
    response = about["id"]
    shown = {"id": item.id, "type": "message", "role": "assistant"}
    at = {
        "response_id": response,
        "item_id": item.id,
        "output_index": 0,
        "content_index": 0,
    }
    self._send("response.created", response={**about, "status": "in_progress"})
    self._send(
        "response.output_item.added",
        response_id=response,
        output_index=0,
        item={**shown, "status": "in_progress", "content": []},
    )
    status, details, said = "completed", None, ""
    try:
      request: dict[str, Any] = {
          "messages": self._messages(instructions, item),
          "modalities": ["text", "audio"],
      }
      if voice:
        request["audio"] = {"voice": voice}
      if response in self._cancelled:
        status = "cancelled"
      else:
        with contextlib.closing(
            self._ask(runners.CHAT_COMPLETIONS, request)
        ) as answer:
          for piece in answer:
            if response in self._cancelled:
              status = "cancelled"
              break
            said += piece.get("content") or ""
            self._say(item, piece, at)
    except Exception as e:  # pylint: disable=broad-exception-caught
      status = "failed"
      error = {"type": "server_error", "message": str(e) or repr(e)}
      details = {"type": "failed", "error": error}
    self._forget_response(response)
    with self._lock:
      item.is_done = True
      if not said:
        self._items = [i for i in self._items if i is not item]
      elif status == "completed" and item in self._items:
        # Nobody needs the sound of what is answered any more.
        for old in self._items[: self._items.index(item)]:
          old.pcm = b""
    self._send("response.output_audio.done", **at)
    self._send("response.output_audio_transcript.done", transcript=said, **at)
    done = {
        **shown,
        "status": "completed" if status == "completed" else "incomplete",
        "content": [{"type": "output_audio", "transcript": said}],
    }
    self._send(
        "response.output_item.done",
        response_id=response,
        output_index=0,
        item=done,
    )
    self._send(
        "response.done",
        response={
            **about,
            "status": status,
            "status_details": details,
            "output": [done],
        },
    )

  def _forget_response(self, response: str) -> None:
    with self._lock:
      self._responses = [r for r in self._responses if r != response]
      self._cancelled.discard(response)

  def _say(
      self, item: _Item, piece: Mapping[str, Any], at: Mapping[str, Any]
  ) -> None:
    """Sends a piece of an answer."""
    text, audio = piece.get("content") or "", piece.get("audio") or b""
    if audio and piece["sample_rate"] != RATE:
      raise runners.Error(f"The sound of the model is not {RATE} Hz.")
    with self._lock:
      if not item.is_cut:
        item.text += text
        item.size += len(audio)
    if text:
      self._send("response.output_audio_transcript.delta", delta=text, **at)
    for i in range(0, len(audio), _MAX_DELTA):
      delta = base64.b64encode(audio[i : i + _MAX_DELTA]).decode("ascii")
      self._send("response.output_audio.delta", delta=delta, **at)


def _check_modalities(fields: Mapping[str, Any]) -> None:
  if fields.get("output_modalities") not in (None, ["audio"]):
    raise ValueError("output_modalities can only be ['audio'].")
