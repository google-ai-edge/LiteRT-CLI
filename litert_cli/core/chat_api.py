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

"""Chats in the API of OpenAI: what `litert serve` reads and writes."""

from __future__ import annotations

import base64
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
import json
import time
from typing import Any
import uuid

from litert_cli import runners
from litert_cli.core import pieces as pieces_lib

# About the service of OpenAI, or for LiteRT CLI. Engines do not get them.
_NOT_FOR_ENGINES = frozenset((
    "metadata",
    "model",
    "prompt_cache_key",
    "safety_identifier",
    "service_tier",
    "store",
    "stream",
    "stream_options",
    "user",
))
# Values that mean the same as no field, which some clients always send.
_DEFAULTS = {
    "frequency_penalty": 0,
    "logprobs": False,
    "modalities": ["text"],
    "n": 1,
    "parallel_tool_calls": True,
    "presence_penalty": 0,
    "response_format": {"type": "text"},
    "stop": [],
    "tool_choice": "auto",
    "tools": [],
}
_TYPES = {
    "audio": dict,
    "max_completion_tokens": int,
    "modalities": list,
    "response_format": dict,
    "seed": int,
    "stream_options": dict,
    "temperature": (int, float),
    "tools": list,
    "top_p": (int, float),
}
_ROLES = ("system", "user", "assistant", "tool")
_MODALITIES = frozenset(("text", "audio"))
_AUDIO_FORMATS = frozenset(("wav", "pcm", "pcm16"))


def _content(message: Mapping[str, Any], known: Collection[str]) -> Any:
  """Returns the content of a message: a text, or parts that are more."""
  content = message.get("content")
  if content is None and message.get("tool_calls"):
    return ""
  if isinstance(content, str):
    return content
  if not isinstance(content, list) or not all(
      isinstance(p, dict) and isinstance(p.get("type"), str) for p in content
  ):
    raise ValueError("Each message needs a content.")
  for part in content:
    if part["type"] == "text" and not isinstance(part.get("text"), str):
      raise ValueError("Each part of type text needs a text.")
    if part["type"] != "text" and part["type"] not in known:
      raise ValueError(f"This model does not take {part['type']}.")
  if any(p["type"] != "text" for p in content):
    return content
  return "".join(p["text"] for p in content)


def _check_call(call: Any) -> None:
  """Raises ValueError if an earlier tool call is not as in the API."""
  try:
    name, arguments = call["function"]["name"], call["function"]["arguments"]
    good = isinstance(name, str) and isinstance(json.loads(arguments), dict)
    good = good and isinstance(call.get("id"), str)
  except (KeyError, TypeError, ValueError):
    good = False
  if not good:
    raise ValueError("A tool call needs an id, a name and arguments in JSON.")


def _message(message: Any, known: Collection[str]) -> dict[str, Any]:
  if not isinstance(message, dict) or "role" not in message:
    raise ValueError("Each message needs a role.")
  role = "system" if message["role"] == "developer" else message["role"]
  if role not in _ROLES:
    raise ValueError(f"There is no role {role!r}.")
  if role == "tool":
    call_id = message.get("tool_call_id")
    if not isinstance(call_id, str) or not call_id.strip():
      raise ValueError("A tool message needs a non-empty tool_call_id.")
  calls = message.get("tool_calls") or []
  if not isinstance(calls, list):
    raise ValueError("tool_calls has the wrong type.")
  for call in calls:
    _check_call(call)
  return {**message, "role": role, "content": _content(message, known)}


def request(
    fields: Mapping[str, Any], known: Collection[str]
) -> dict[str, Any]:
  """Returns the request for an engine.

  The fields are those of the API, but there is one way to say each thing:
  `max_completion_tokens` and not `max_tokens`, the role `system` and not
  `developer`, a text and not parts of text, and no field with its default.

  Args:
    fields: The body of the request.
    known: The fields that the engine understands.

  Raises:
    ValueError: If the request is wrong.
  """
  result = {
      k: v
      for k, v in fields.items()
      if k not in _NOT_FOR_ENGINES
      and v is not None
      and (k not in _DEFAULTS or v != _DEFAULTS[k])
  }
  limit = result.pop("max_tokens", None)
  if limit is not None:
    result.setdefault("max_completion_tokens", limit)
  for name, kind in _TYPES.items():
    value = fields.get(name) if name == "stream_options" else result.get(name)
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, kind)
    ):
      raise ValueError(f"{name} has the wrong type.")
  for name, value in (
      ("stream", fields.get("stream")),
      (
          "include_usage",
          (fields.get("stream_options") or {}).get("include_usage"),
      ),
  ):
    if value is not None and not isinstance(value, bool):
      raise ValueError(f"{name} must be true or false.")
  if result.get("max_completion_tokens", 1) < 1:
    raise ValueError("max_tokens must be at least 1.")
  temp = result.get("temperature")
  if temp is not None and not 0 <= temp <= 2:
    raise ValueError("temperature must be between 0 and 2.")
  top_p = result.get("top_p")
  if top_p is not None and not 0 < top_p <= 1:
    raise ValueError("top_p must be in (0, 1].")
  if "stop" in result:
    raw_stop = result["stop"]
    if isinstance(raw_stop, str):
      if len(raw_stop) > _MAX_STOP_LENGTH:
        raise ValueError(
            f"Each stop sequence must be at most {_MAX_STOP_LENGTH} characters."
        )
      stops = [raw_stop] if raw_stop else []
    elif isinstance(raw_stop, list) and all(
        isinstance(s, str) for s in raw_stop
    ):
      if len(raw_stop) > _MAX_STOP_SEQUENCES:
        raise ValueError(
            f"stop accepts at most {_MAX_STOP_SEQUENCES} sequences."
        )
      for s in raw_stop:
        if len(s) > _MAX_STOP_LENGTH:
          raise ValueError(
              f"Each stop sequence must be at most {_MAX_STOP_LENGTH}"
              " characters."
          )
      stops = list(dict.fromkeys(s for s in raw_stop if s))
    else:
      raise ValueError("stop must be a string or list of strings.")
    if stops:
      result["stop"] = stops
    else:
      del result["stop"]
  tool_names: set[str] = set()
  for tool in result.get("tools", ()):
    try:
      name = tool["function"]["name"]
      if not isinstance(name, str) or not name.strip():
        raise TypeError("empty tool name")
      tool_names.add(name)
    except (KeyError, TypeError) as e:
      raise ValueError("Each tool needs a function with a name.") from e
  if "tool_choice" in result:
    choice = result["tool_choice"]
    if choice == "none":
      result.pop("tools", None)
      del result["tool_choice"]
    elif choice == "auto":
      pass
    elif choice == "required":
      if not tool_names:
        raise ValueError("tool_choice='required' requires non-empty tools.")
    elif (
        isinstance(choice, dict)
        and choice.get("type") == "function"
        and isinstance(choice.get("function"), dict)
        and isinstance(choice["function"].get("name"), str)
    ):
      wanted = choice["function"]["name"]
      if wanted not in tool_names:
        raise ValueError(f"Unknown tool {wanted!r} in tool_choice.")
    else:
      raise ValueError("tool_choice is wrong.")
  form = result.get("response_format")
  if form and form.get("type") != "json_object":
    schema = form.get("json_schema")
    if form.get("type") != "json_schema" or not (
        isinstance(schema, dict) and isinstance(schema.get("schema"), dict)
    ):
      raise ValueError("response_format is wrong.")
  modalities = result.get("modalities")
  if modalities is not None:
    if not modalities or not all(
        isinstance(m, str) and m in _MODALITIES for m in modalities
    ):
      raise ValueError("modalities must be a non-empty list of text or audio.")
  audio = result.get("audio")
  if audio is not None:
    if "audio" not in (modalities or ()):
      raise ValueError("audio requires 'audio' in modalities.")
    voice = audio.get("voice")
    if voice is not None and not isinstance(voice, str):
      raise ValueError("audio.voice must be text.")
    audio_format = audio.get("format")
    if audio_format is not None and (
        not isinstance(audio_format, str)
        or audio_format.lower() not in _AUDIO_FORMATS
    ):
      raise ValueError("audio.format must be wav or pcm16.")
    if (
        fields.get("stream")
        and isinstance(audio_format, str)
        and audio_format.lower() == "wav"
    ):
      raise ValueError(
          "Streaming audio requires audio.format='pcm16', not 'wav'."
      )
  messages = result.get("messages")
  if not isinstance(messages, list) or not messages:
    raise ValueError("messages is missing.")
  result["messages"] = [_message(m, known) for m in messages]
  return result


_MAX_STOP_SEQUENCES = 64
_MAX_STOP_LENGTH = 256


def match_stop(text: str, stops: Sequence[str]) -> tuple[str, str | None]:
  """Cuts `text` before the earliest stop string, returning `(trimmed, match)`."""
  earliest = -1
  matched: str | None = None
  for s in stops:
    if not s:
      continue
    idx = text.find(s)
    if idx != -1 and (earliest == -1 or idx < earliest):
      earliest = idx
      matched = s
  if earliest == -1:
    return text, None
  return text[:earliest], matched


def apply_stop(
    pieces: Iterator[Mapping[str, Any]], stops: Sequence[str]
) -> Iterator[Mapping[str, Any]]:
  """Yields chat pieces, stopping `content` at the first matching stop string.

  Buffers the trailing `max(len(s)) - 1` characters of `content` so stop strings
  split across chunks are still caught. Closes `pieces` early on match and sets
  `finish_reason` to `"stop"`.
  """
  non_empty = list(dict.fromkeys(s for s in stops if s))
  if not non_empty:
    yield from pieces
    return
  hold = max(len(s) for s in non_empty) - 1
  buf = ""
  try:
    for piece in pieces:
      text = piece.get("content") or ""
      rest = {k: v for k, v in piece.items() if k != "content"}
      flush = bool(
          rest.get("tool_calls")
          or rest.get("finish_reason")
          or rest.get("usage")
      )
      if not text:
        if buf and flush:
          yield {"content": buf}
          buf = ""
        if rest:
          yield rest
        continue
      buf += text
      trimmed, matched = match_stop(buf, non_empty)
      if matched is not None:
        if rest.get("reasoning_content"):
          yield {"reasoning_content": rest["reasoning_content"]}
        if trimmed:
          yield {"content": trimmed}
        final: dict[str, Any] = {"finish_reason": "stop"}
        if rest.get("usage"):
          final["usage"] = rest["usage"]
        yield final
        return
      out: dict[str, Any] = dict(rest)
      if len(buf) > hold:
        emit = len(buf) - hold
        out["content"] = buf[:emit]
        buf = buf[emit:]
      if flush and buf:
        out["content"] = (out.get("content") or "") + buf
        buf = ""
      if out:
        yield out
    if buf:
      yield {"content": buf}
  finally:
    close = getattr(pieces, "close", None)
    if callable(close):
      close()


def _calls(
    calls: Iterable[Mapping[str, Any]], first: int = 0
) -> list[dict[str, Any]]:
  return [
      {"index": i, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function"}
      | dict(call)
      for i, call in enumerate(calls, first)
  ]


def _usage(last: Mapping[str, Any]) -> dict[str, Any]:
  usage = {"prompt_tokens": 0, "completion_tokens": 0, **(last.get("usage") or {})}
  total = usage["prompt_tokens"] + usage["completion_tokens"]
  return {**usage, "total_tokens": total}


def _head(fields: Mapping[str, Any], kind: str) -> dict[str, Any]:
  return {
      "id": f"chatcmpl-{uuid.uuid4().hex}",
      "object": kind,
      "created": int(time.time()),
      "model": fields["model"],
  }


def answer(
    fields: Mapping[str, Any], pieces: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
  """Returns the whole answer to a request."""
  text = "".join(p.get("content") or "" for p in pieces)
  calls = _calls(c for p in pieces for c in p.get("tool_calls") or ())
  message: dict[str, Any] = {"role": "assistant", "content": text}
  reasoning = "".join(p.get("reasoning_content") or "" for p in pieces)
  if reasoning:
    message["reasoning_content"] = reasoning
  audio_pieces = [p for p in pieces if p.get("audio")]
  if audio_pieces:
    audio_cfg = fields.get("audio") or {}
    audio_format = str(audio_cfg.get("format") or "wav").lower()
    if audio_format in ("pcm", "pcm16"):
      audio_bytes = b"".join(p["audio"] for p in audio_pieces)
    else:
      audio_bytes = pieces_lib.wav(audio_pieces)
    message["audio"] = {
        "id": f"audio_{uuid.uuid4().hex[:24]}",
        "data": base64.b64encode(audio_bytes).decode("ascii"),
        "transcript": text,
        "expires_at": int(time.time()) + 3600,
    }
  last = pieces[-1] if pieces else {}
  finish = last.get("finish_reason") or "stop"
  if calls:
    for call in calls:
      del call["index"]
    message.update(content=text or None, tool_calls=calls)
    finish = "tool_calls"
  choice = {"index": 0, "message": message, "finish_reason": finish}
  return {
      **_head(fields, "chat.completion"),
      "choices": [choice],
      "usage": _usage(last),
  }


def events(
    fields: Mapping[str, Any], pieces: Iterator[Mapping[str, Any]]
) -> Iterator[str]:
  """Yields the events that stream an answer.

  Args:
    fields: The body of the request.
    pieces: The answer of the engine.

  Raises:
    ValueError: If the request is wrong. Only before the first event.
    runners.Error: If the engine has failed. Only before the first event; later
      it is told in an event.
  """
  audio_cfg = fields.get("audio")
  if (
      isinstance(audio_cfg, Mapping)
      and isinstance(audio_cfg.get("format"), str)
      and audio_cfg["format"].lower() == "wav"
  ):
    raise ValueError(
        "Streaming audio requires audio.format='pcm16', not 'wav'."
    )
  head = _head(fields, "chat.completion.chunk")

  def event(delta: Mapping[str, Any], finish: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return json.dumps({**head, "choices": [choice]})

  piece = last = next(pieces, {})
  yield event({"role": "assistant", "content": ""})
  count = 0
  audio_id: str | None = None
  try:
    while piece is not None:
      last = piece
      for name in ("reasoning_content", "content"):
        if piece.get(name):
          yield event({name: piece[name]})
      if piece.get("audio"):
        if audio_id is None:
          audio_id = f"audio_{uuid.uuid4().hex[:24]}"
        yield event({
            "audio": {
                "id": audio_id,
                "data": base64.b64encode(piece["audio"]).decode("ascii"),
            }
        })
      if piece.get("tool_calls"):
        yield event({"tool_calls": _calls(piece["tool_calls"], count)})
        count += len(piece["tool_calls"])
      piece = next(pieces, None)
  except (ValueError, runners.Error) as e:
    yield json.dumps({"error": {"message": str(e), "type": "server_error"}})
    return
  yield event({}, "tool_calls" if count else last.get("finish_reason") or "stop")
  if (fields.get("stream_options") or {}).get("include_usage"):
    yield json.dumps({**head, "choices": [], "usage": _usage(last)})
  yield "[DONE]"
