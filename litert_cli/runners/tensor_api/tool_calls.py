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

"""Reads the tool calls that models write, each family in its own way."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
import json
import re
from typing import Any

# The tokens around a tool call.
MARKS = (
    ("<tool_call>", "</tool_call>"),  # Qwen
    ("<|tool_call_start|>", "<|tool_call_end|>"),  # LFM2
    ("<|tool_call>", "<tool_call|>"),  # Gemma 4
)
_QUOTE = '<|"|>'  # Around texts in Gemma 4.


def _types(tools: Iterable[Mapping[str, Any]], name: str) -> dict[str, Any]:
  """Returns the types of the parameters of a function."""
  for tool in tools:
    function = tool["function"]
    if function["name"] == name:
      properties = (function.get("parameters") or {}).get("properties") or {}
      return {k: v.get("type") for k, v in properties.items()}
  return {}


def _xml(text: str, tools: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """<function=f><parameter=x>1</parameter></function>, as in Qwen3.5."""
  name = re.match(r"<function=([^>\s]+)>", text)[1]
  types = _types(tools, name)
  arguments = {}
  parameter = re.compile(
      r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL
  )
  # If the answer was cut off, a call without the rest would be another one.
  rest = parameter.sub("", text).removeprefix(f"<function={name}>").strip()
  if rest != "</function>":
    raise ValueError("The call is not complete.")
  for key, value in parameter.findall(text):
    if types.get(key) != "string":
      try:
        value = json.loads(value)
      except ValueError:
        pass  # A text after all.
    arguments[key] = value
  return {"name": name, "arguments": arguments}


def _python(text: str) -> list[dict[str, Any]]:
  """[f(x=1), g()], as in LFM2."""
  # JSON words that are not Python.
  words = {"true": True, "false": False, "null": None}

  def value(node: ast.expr) -> Any:
    if isinstance(node, ast.Name) and node.id in words:
      return words[node.id]
    if isinstance(node, ast.List | ast.Tuple):
      return [value(n) for n in node.elts]
    if isinstance(node, ast.Dict):
      keys = [value(k) for k in node.keys]
      if not all(isinstance(k, str) for k in keys):
        raise ValueError("not JSON")
      return dict(zip(keys, map(value, node.values)))
    literal = ast.literal_eval(node)
    if not isinstance(literal, str | int | float | None):  # Also of a key.
      raise ValueError("not JSON")
    return literal

  calls = []
  for node in ast.parse(text, mode="eval").body.elts:
    if (
        not isinstance(node, ast.Call)
        or node.args
        or any(k.arg is None for k in node.keywords)
    ):
      raise ValueError("not a call with names")
    arguments = {k.arg: value(k.value) for k in node.keywords}
    calls.append({"name": ast.unparse(node.func), "arguments": arguments})
  return calls


class _Gemma:
  """call:f{x:1,y:<|"|>text<|"|>}, as in Gemma 4."""

  def __init__(self, text: str):
    self._text = text
    self._at = 0

  def _take(self, pattern: str) -> str | None:
    found = re.compile(pattern, re.DOTALL).match(self._text, self._at)
    if not found:
      return None
    self._at = found.end()
    return found[0]

  def _need(self, pattern: str) -> str:
    taken = self._take(pattern)
    if taken is None:
      raise ValueError(f"unexpected {self._text[self._at:][:20]!r}")
    return taken

  def _value(self) -> Any:
    """Reads a text, an object, a list, a number or a word."""
    self._take(r"\s+")
    if self._take(re.escape(_QUOTE)):
      return self._need(f".*?{re.escape(_QUOTE)}")[: -len(_QUOTE)]
    if self._take(r"\{"):
      found = {}
      while not self._take(r"\s*\}"):
        key = self._need(f"\\s*({re.escape(_QUOTE)})?[^:{{}}]+?\\1?\\s*:")
        key = key[:-1].strip().removeprefix(_QUOTE).removesuffix(_QUOTE)
        found[key] = self._value()
        self._take(r"\s*,")
      return found
    if self._take(r"\["):
      values = []
      while not self._take(r"\s*\]"):
        values.append(self._value())
        self._take(r"\s*,")
      return values
    word = self._need(r"[^,{}\[\]]+").strip()
    try:
      return json.loads(word)
    except ValueError:
      return word

  def call(self) -> dict[str, Any]:
    name = self._need(r"call:[^{]+")[len("call:") :].strip()
    return {"name": name, "arguments": self._value()}


def parse(
    text: str, tools: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
  """Returns the calls in the text between two marks.

  Args:
    text: What the model wrote.
    tools: The functions that it may call.

  Raises:
    ValueError: If it cannot be read.
  """
  text = text.strip()
  try:
    if text.startswith("<function="):
      calls = [_xml(text, tools)]
    elif text.startswith("call:"):
      calls = [_Gemma(text).call()]
    elif text.startswith("["):
      calls = _python(text)
    else:
      call = json.loads(text)
      arguments = call.get("arguments") or {}
      if isinstance(arguments, str):
        arguments = json.loads(arguments)
      calls = [{"name": call["name"], "arguments": arguments}]
  except (AttributeError, KeyError, SyntaxError, TypeError) as e:
    raise ValueError(f"not a tool call: {text!r}") from e
  if not all(isinstance(c["arguments"], dict) for c in calls):
    raise ValueError(f"not a tool call: {text!r}")
  return calls
