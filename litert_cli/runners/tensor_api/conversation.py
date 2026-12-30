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

"""Turns conversations into tokens, and tokens into text and tool calls."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import json
import os
import pathlib
from typing import Any

import jinja2
from jinja2 import ext
from jinja2 import sandbox
from litert_cli.runners.tensor_api import tool_calls
import llguidance
import tokenizers
from tokenizers import decoders

# The tokens around what a model thinks before it answers.
_THINKING = (("<think>", "</think>"), ("<|channel>", "<channel|>"))
# With these a model starts to make up the result of a tool.
_RESULTS = ("<|tool_response>",)


class _Generation(ext.Extension):
  """`{% generation %}` marks answers for training. It is not needed here."""

  tags = {"generation"}

  def parse(self, parser):
    next(parser.stream)
    return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def _refuse(message: str) -> None:
  raise jinja2.TemplateError(message)


def _to_json(value: Any, **options: Any) -> str:
  known = {k: options.get(k) for k in ("indent", "separators")}
  known["sort_keys"] = options.get("sort_keys", False)
  return json.dumps(value, ensure_ascii=False, **known)


class Format:
  """The tokenizer and the chat template of a model."""

  def __init__(self, folder: pathlib.Path):
    self._file = (folder / "tokenizer.json").read_text(encoding="utf-8")
    self.tokenizer = tokenizers.Tokenizer.from_str(self._file)
    config = json.loads(
        (folder / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    template = folder / "chat_template.jinja"
    if template.is_file():
      text = template.read_text(encoding="utf-8")
    else:
      text = config["chat_template"]
    self._names = {}
    for name in ("bos_token", "eos_token"):
      token = config.get(name)
      self._names[name] = token["content"] if isinstance(token, dict) else token
    # The template comes from the model, so it must not reach Python objects.
    environment = sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[ext.loopcontrols, _Generation],
    )
    environment.globals["raise_exception"] = _refuse
    environment.filters["tojson"] = _to_json
    self._template = environment.from_string(text)
    self.calls = self._pairs(tool_calls.MARKS)
    self.thoughts = self._pairs(_THINKING)
    self.results = {self.tokenizer.token_to_id(r) for r in _RESULTS} - {None}
    self._guide_tokenizer = None

  def _pairs(self, marks: Sequence[tuple[str, str]]) -> dict[int, int]:
    """Returns the tokens of those marks that the model has."""
    ids = [tuple(map(self.tokenizer.token_to_id, pair)) for pair in marks]
    return {a: b for a, b in ids if a is not None and b is not None}

  def tokens(
      self,
      messages: Sequence[Mapping[str, Any]],
      tools: Sequence[Mapping[str, Any]] = (),
      thinking: bool = False,
  ) -> tuple[list[int], list[int]]:
    """Returns the conversation in the format of the model.

    The second list is only the end of it, where the template starts the answer.

    Args:
      messages: As in the API of OpenAI.
      tools: As in the API of OpenAI.
      thinking: Whether the model should think before it answers.
    """
    names = {}  # Of the functions that were called, by id.
    for_template = []
    for message in messages:
      message = dict(message)
      if message.get("tool_calls"):  # Templates want objects, not JSON text.
        message["tool_calls"] = calls = [
            {**c, "function": dict(c["function"])}
            for c in message["tool_calls"]
        ]
        for call in calls:
          function = call["function"]
          function["arguments"] = json.loads(function["arguments"])
          names[call["id"]] = function["name"]
      if message["role"] == "tool":
        name = names.get(message.get("tool_call_id"), "")
        message.setdefault("name", name)
      for_template.append(message)
    try:
      text, before = (
          self._template.render(
              messages=for_template,
              tools=[dict(t) for t in tools] or None,
              add_generation_prompt=opens,
              enable_thinking=thinking,
              **self._names,
          )
          for opens in (True, False)
      )
    except (jinja2.TemplateError, TypeError) as e:
      raise ValueError(f"This model cannot read the messages: {e}") from e
    opening = text[len(os.path.commonprefix((text, before))) :]
    return tuple(
        self.tokenizer.encode(t, add_special_tokens=False).ids
        for t in (text, opening)
    )

  def guide(self, schema: Mapping[str, Any], vocab_size: int) -> Any:
    """Returns what tells which tokens keep the answer in a JSON schema.

    Args:
      schema: The schema.
      vocab_size: How many tokens the model knows.
    """
    if self._guide_tokenizer is None:
      eos = self._names["eos_token"]
      self._guide_tokenizer = llguidance.LLTokenizer(
          self._file,
          n_vocab=vocab_size,
          eos_token=self.tokenizer.token_to_id(eos) if eos else None,
      )
    # Models like to indent. Without a limit they can go on with it forever.
    grammar = llguidance.LLMatcher.grammar_from_json_schema(
        json.dumps(schema), defaults={"whitespace_pattern": r"[ \n]{0,24}"}
    )
    matcher = llguidance.LLMatcher(self._guide_tokenizer, grammar)
    if matcher.is_error():
      raise ValueError(
          f"This JSON schema cannot be used: {matcher.get_error()}"
      )
    return matcher


class Reader:
  """Reads the tokens of one answer."""

  def __init__(
      self,
      form: Format,
      opening: Sequence[int],
      tools: Sequence[Mapping[str, Any]],
  ):
    self._form = form
    self._tools = tools
    self._text = decoders.DecodeStream(skip_special_tokens=True)
    self._end = None  # The token that ends the thoughts or the call.
    self._in_call = False
    self._tokens = []  # Of the call.
    self._spaces = ""  # Dropped around tool calls.
    self._called = False
    # A template can open the thoughts. What a user writes cannot.
    for token in opening:
      if token in form.thoughts:
        self._end = form.thoughts[token]
      elif token == self._end:
        self._end = None

  def read(self, token: int) -> Iterator[dict[str, Any]]:
    """Yields what one more token brings."""
    form = self._form
    if token == self._end:
      self._end = None
      if self._in_call:
        yield self._call()
      else:
        self._text = decoders.DecodeStream(skip_special_tokens=True)
    elif self._in_call:
      self._tokens.append(token)
    elif self._end is None and token in form.thoughts:
      self._end = form.thoughts[token]
    elif self._end is None and self._tools and token in form.calls:
      self._end = form.calls[token]
      self._in_call = self._called = True
      self._spaces = ""
    else:
      # Some letters have several tokens. This waits for all of them.
      text = self._text.step(form.tokenizer, token)
      if not text:
        return
      if self._end is not None:
        yield {"reasoning_content": text}
        return
      text = self._spaces + text
      shown = text.rstrip()
      self._spaces = text[len(shown) :]
      if shown:
        yield {"content": shown}

  def _call(self) -> dict[str, Any]:
    """Returns the tool calls, or their text if they cannot be read."""
    text = self._form.tokenizer.decode(self._tokens, skip_special_tokens=False)
    self._in_call = False
    self._tokens = []
    self._text = decoders.DecodeStream(skip_special_tokens=True)
    try:
      calls = tool_calls.parse(text, self._tools)
      for call in calls:
        call["arguments"] = json.dumps(
            call["arguments"], ensure_ascii=False, allow_nan=False
        )
    except ValueError:
      return {"content": text}
    return {"tool_calls": [{"function": call} for call in calls]}

  def finish(self) -> Iterator[dict[str, Any]]:
    """Yields what is left when the answer has ended."""
    if self._in_call and self._tokens:  # The end mark is sometimes missing.
      yield self._call()
    elif self._spaces and not self._called:
      yield {"content": self._spaces}
