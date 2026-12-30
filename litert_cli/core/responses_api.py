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

"""OpenAI `/v1/responses` adapter over `chat_api` for `EngineRunner` models."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import json
import time
from typing import Any
import uuid

from litert_cli import runners
from litert_cli.core import chat_api


def _normalize_content(raw: Any) -> Any:
  if raw is None:
    return ""
  if isinstance(raw, str):
    return raw
  if not isinstance(raw, list):
    raise ValueError("content must be text or a list of parts.")
  parts = []
  for part in raw:
    if not isinstance(part, dict):
      raise ValueError("Each content part must be an object.")
    kind = part.get("type")
    if kind in ("input_text", "output_text", "text"):
      text = part.get("text")
      if not isinstance(text, str):
        raise ValueError("Each text part needs a string text field.")
      parts.append({"type": "text", "text": text})
    else:
      parts.append(part)
  return parts


def _convert_tools(raw_tools: Any) -> list[dict[str, Any]]:
  if not isinstance(raw_tools, list):
    raise ValueError("tools must be a list.")
  out = []
  for tool in raw_tools:
    if not isinstance(tool, dict):
      raise ValueError("Each tool must be an object.")
    if tool.get("type") != "function":
      raise ValueError(f"Unsupported tool type {tool.get('type')!r}.")
    if "function" in tool:
      out.append(tool)
    else:
      fn = {
          k: tool[k]
          for k in ("name", "description", "parameters", "strict")
          if k in tool
      }
      out.append({"type": "function", "function": fn})
  return out


def to_chat_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
  """Converts a `/v1/responses` request body into `/v1/chat/completions` fields."""
  if fields.get("previous_response_id") is not None:
    raise ValueError(
        "previous_response_id is not supported by this stateless adapter; send"
        " the conversation history inline in input."
    )
  if "input" not in fields:
    raise ValueError("input is missing.")
  messages: list[dict[str, Any]] = []
  instructions = fields.get("instructions")
  if instructions is not None:
    if not isinstance(instructions, str):
      raise ValueError("instructions must be a string.")
    if instructions:
      messages.append({"role": "system", "content": instructions})

  raw_input = fields["input"]
  if isinstance(raw_input, str):
    messages.append({"role": "user", "content": raw_input})
  elif isinstance(raw_input, list) and raw_input:
    for item in raw_input:
      if not isinstance(item, dict):
        raise ValueError("Each input item must be an object.")
      kind = item.get("type")
      if kind == "function_call_output":
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
          raise ValueError("function_call_output needs a call_id.")
        output = item.get("output", "")
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": (
                output if isinstance(output, str) else json.dumps(output)
            ),
        })
      elif kind == "function_call":
        call_id = item.get("call_id")
        name = item.get("name")
        if not isinstance(call_id, str) or not isinstance(name, str):
          raise ValueError("function_call needs call_id and name.")
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": item.get("arguments", "{}"),
                },
            }],
        })
      elif kind == "item_reference":
        raise ValueError(
            "item_reference is not supported by this stateless adapter; send"
            " the referenced item inline."
        )
      elif kind not in (None, "message"):
        raise ValueError(f"Unsupported input item type {kind!r}.")
      else:
        role = item.get("role")
        if not isinstance(role, str) or not role.strip():
          raise ValueError("Each message input item needs a role.")
        messages.append({
            "role": role,
            "content": _normalize_content(item.get("content", "")),
        })
  else:
    raise ValueError("input must be a string or non-empty list of items.")

  chat: dict[str, Any] = {
      "model": fields.get("model"),
      "messages": messages,
  }
  if fields.get("max_output_tokens") is not None:
    chat["max_completion_tokens"] = fields["max_output_tokens"]
  if fields.get("tools") is not None:
    chat["tools"] = _convert_tools(fields["tools"])
  choice = fields.get("tool_choice")
  if choice is not None:
    if (
        isinstance(choice, dict)
        and choice.get("type") == "function"
        and "name" in choice
    ):
      chat["tool_choice"] = {
          "type": "function",
          "function": {"name": choice["name"]},
      }
    else:
      chat["tool_choice"] = choice
  for key in (
      "temperature",
      "top_p",
      "seed",
      "stop",
      "parallel_tool_calls",
      "stream",
      "user",
      "metadata",
      "store",
  ):
    if key in fields:
      chat[key] = fields[key]
  if "text" in fields and fields["text"] is not None:
    text_cfg = fields["text"]
    if not isinstance(text_cfg, Mapping):
      raise ValueError("text must be an object.")
    fmt = text_cfg.get("format")
    if fmt is not None:
      if not isinstance(fmt, Mapping):
        raise ValueError("text.format must be an object.")
      ftype = fmt.get("type")
      if ftype == "text":
        pass
      elif ftype == "json_object":
        chat["response_format"] = {"type": "json_object"}
      elif ftype == "json_schema":
        name = fmt.get("name")
        schema = fmt.get("schema")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(schema, Mapping)
        ):
          raise ValueError("text.format json_schema requires name and schema.")
        js: dict[str, Any] = {"name": name, "schema": dict(schema)}
        if "description" in fmt:
          js["description"] = fmt["description"]
        if "strict" in fmt:
          js["strict"] = fmt["strict"]
        chat["response_format"] = {"type": "json_schema", "json_schema": js}
      else:
        raise ValueError(f"Unsupported text.format type {ftype!r}.")
  return chat


def _skeleton(
    resp_id: str, created: int, model: str, status: str
) -> dict[str, Any]:
  return {
      "id": resp_id,
      "object": "response",
      "created_at": created,
      "status": status,
      "model": model,
      "output": [],
  }


def _usage(raw: Mapping[str, Any] | None) -> dict[str, int]:
  prompt = int((raw or {}).get("prompt_tokens") or 0)
  completion = int((raw or {}).get("completion_tokens") or 0)
  return {
      "input_tokens": prompt,
      "output_tokens": completion,
      "total_tokens": prompt + completion,
  }


def answer(model: str, chat_response: Mapping[str, Any]) -> dict[str, Any]:
  """Converts a `chat_api.answer` dict into a `/v1/responses` object."""
  choice = (chat_response.get("choices") or [{}])[0]
  message = choice.get("message") or {}
  text = message.get("content") or ""
  calls = message.get("tool_calls") or []
  finish = choice.get("finish_reason") or "stop"
  output: list[dict[str, Any]] = []
  if text or not calls:
    output.append({
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
  for call in calls:
    fn = call.get("function") or {}
    output.append({
        "id": f"fc_{uuid.uuid4().hex[:24]}",
        "type": "function_call",
        "call_id": call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
        "name": fn.get("name", ""),
        "arguments": fn.get("arguments", "{}"),
        "status": "completed",
    })
  incomplete = finish == "length"
  resp = _skeleton(
      f"resp_{uuid.uuid4().hex[:24]}",
      int(time.time()),
      model,
      "incomplete" if incomplete else "completed",
  )
  resp["incomplete_details"] = (
      {"reason": "max_output_tokens"} if incomplete else None
  )
  resp["output"] = output
  resp["output_text"] = text
  resp["usage"] = _usage(chat_response.get("usage"))
  return resp


def events(
    model: str, pieces: Iterator[Mapping[str, Any]]
) -> Iterator[tuple[str, str]]:
  """Yields `(event_name, json_data)` SSE tuples for `/v1/responses`."""
  resp_id = f"resp_{uuid.uuid4().hex[:24]}"
  created = int(time.time())
  first = next(pieces, {})

  def emit(kind: str, payload: Mapping[str, Any]) -> tuple[str, str]:
    return kind, json.dumps({"type": kind, **payload})

  yield emit(
      "response.created",
      {"response": _skeleton(resp_id, created, model, "in_progress")},
  )
  yield emit(
      "response.in_progress",
      {"response": _skeleton(resp_id, created, model, "in_progress")},
  )

  msg_id = ""
  msg_open = False
  output_index = 0
  text_parts: list[str] = []
  done_items: list[dict[str, Any]] = []
  collected_pieces: list[Mapping[str, Any]] = []

  def close_message() -> Iterator[tuple[str, str]]:
    nonlocal msg_open, output_index
    full_text = "".join(text_parts)
    text_parts.clear()
    part = {"type": "output_text", "text": full_text, "annotations": []}
    done_item = {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }
    yield emit(
        "response.output_text.done",
        {
            "item_id": msg_id,
            "output_index": output_index,
            "content_index": 0,
            "text": full_text,
        },
    )
    yield emit(
        "response.content_part.done",
        {
            "item_id": msg_id,
            "output_index": output_index,
            "content_index": 0,
            "part": part,
        },
    )
    yield emit(
        "response.output_item.done",
        {"output_index": output_index, "item": done_item},
    )
    done_items.append(done_item)
    output_index += 1
    msg_open = False

  piece: Mapping[str, Any] | None = first
  try:
    while piece is not None:
      collected_pieces.append(piece)
      delta = piece.get("content") or ""
      if delta:
        if not msg_open:
          msg_id = f"msg_{uuid.uuid4().hex[:24]}"
          msg_open = True
          yield emit(
              "response.output_item.added",
              {
                  "output_index": output_index,
                  "item": {
                      "id": msg_id,
                      "type": "message",
                      "role": "assistant",
                      "status": "in_progress",
                      "content": [],
                  },
              },
          )
          yield emit(
              "response.content_part.added",
              {
                  "item_id": msg_id,
                  "output_index": output_index,
                  "content_index": 0,
                  "part": {
                      "type": "output_text",
                      "text": "",
                      "annotations": [],
                  },
              },
          )
        text_parts.append(delta)
        yield emit(
            "response.output_text.delta",
            {
                "item_id": msg_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta,
            },
        )
      if piece.get("tool_calls"):
        if msg_open:
          yield from close_message()
        for call in piece["tool_calls"]:
          fn = call.get("function") or {}
          fc_id = f"fc_{uuid.uuid4().hex[:24]}"
          call_id = call.get("id") or f"call_{uuid.uuid4().hex[:24]}"
          args = fn.get("arguments", "{}")
          item = {
              "id": fc_id,
              "type": "function_call",
              "call_id": call_id,
              "name": fn.get("name", ""),
              "arguments": "",
              "status": "in_progress",
          }
          yield emit(
              "response.output_item.added",
              {"output_index": output_index, "item": item},
          )
          yield emit(
              "response.function_call_arguments.delta",
              {"item_id": fc_id, "output_index": output_index, "delta": args},
          )
          yield emit(
              "response.function_call_arguments.done",
              {
                  "item_id": fc_id,
                  "output_index": output_index,
                  "arguments": args,
              },
          )
          done_fc = {**item, "arguments": args, "status": "completed"}
          yield emit(
              "response.output_item.done",
              {"output_index": output_index, "item": done_fc},
          )
          done_items.append(done_fc)
          output_index += 1
      piece = next(pieces, None)
  except (ValueError, runners.Error) as e:
    failed = _skeleton(resp_id, created, model, "failed")
    failed["error"] = {"message": str(e), "code": "server_error"}
    yield emit("response.failed", {"response": failed})
    return

  if msg_open:
    yield from close_message()

  final = answer(model, chat_api.answer({"model": model}, collected_pieces))
  final["id"] = resp_id
  final["created_at"] = created
  final["output"] = done_items
  final["output_text"] = "".join(
      part.get("text", "")
      for item in done_items
      if item.get("type") == "message"
      for part in item.get("content", ())
  )
  terminal = (
      "response.incomplete"
      if final["status"] == "incomplete"
      else "response.completed"
  )
  yield emit(terminal, {"response": final})
