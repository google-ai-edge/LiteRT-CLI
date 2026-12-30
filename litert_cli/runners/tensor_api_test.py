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

import importlib
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from absl.testing import absltest
import huggingface_hub
from litert_cli import runners
from litert_cli.core import chat_api
from litert_cli.runners import tensor_api
from litert_cli.runners.tensor_api import tool_calls

try:
  conversation = importlib.import_module(f"{tensor_api.__name__}.conversation")
  tokenizers = importlib.import_module("tokenizers")
except ImportError:  # They are optional.
  conversation = tokenizers = None

# Answers like the real program, and writes down what it gets.
_FAKE = r"""#!/bin/sh
printf '%s\n' "$*" > "$0.log"
case "$*" in *gpu*) echo "no GPU" >&2; exit 1 ;; esac
echo loading
echo "@@ ready ${VERSION:-1} qwen3 100 xnnpack 12"
while read -r line; do
  printf '%s\n' "$line" >> "$0.log"
  case "$line" in
    "run 7 "*) echo '@@ wrong too long'; continue ;;
    "run 8 "*) echo '@@ error broken'; continue ;;
    "run 9 "*) echo "out of memory" >&2; exit 3 ;;
    "run 5 "*) for t in $TOKENS; do echo "@@ token $t"; done
      echo "@@ end ${REASON:-stop} 4 0 1 1" ;;
    "run 6 "*) echo '@@ mask' ;;
    "mask stop") echo '@@ end stop 4 0 1 1' ;;
    mask*) echo '@@ token 2'; echo '@@ mask' ;;
    run*) echo '@@ token 2'; echo '@@ token 3'; echo '@@ end stop 4 0 1 1' ;;
  esac
done
"""
_TEMPLATE = (
    "{% for m in messages %}{% generation %}{{ m.role[0] }} {{ m.content }} "
    "{% endgeneration %}{% endfor %}"
    "{% if tools %}{{ tools[0].function.name }} {% endif %}"
    "{% if add_generation_prompt and enable_thinking %}<think>{% endif %}"
    "{% if messages[0].role == 'assistant' %}"
    "{{ raise_exception('no question') }}{% endif %}"
)
_WORDS = (
    "?",
    "u",
    "a",
    "b",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    '{"name":"f"}',
    "<|tool_response>",
    "nonsense",
    "f",
    "<function=f><parameter=x>12",
)
_TOOL = {"type": "function", "function": {"name": "f"}}


def _ask(*contents: str, **fields) -> dict[str, object]:
  messages = [{"role": "user", "content": c} for c in contents]
  return {"messages": messages, **fields}


def _joined(pieces) -> tuple[str, list[object], str]:
  """Returns the text, the tool calls and why the answer ended."""
  pieces = list(pieces)
  return (
      "".join(p.get("content", "") for p in pieces),
      [c for p in pieces for c in p.get("tool_calls", ())],
      pieces[-1]["finish_reason"],
  )


class ToolCallsTest(absltest.TestCase):

  def test_each_family(self):
    parameters = {
        "properties": {"s": {"type": "string"}, "n": {"type": "integer"}}
    }
    tools = [{"function": {"name": "f", "parameters": parameters}}]
    expected = {"s": "1 'x'\n<b>", "n": -2, "l": ["a", 1.5], "o": {"k": True}}
    for text in (
        json.dumps({"name": "f", "arguments": expected}),
        json.dumps({"name": "f", "arguments": json.dumps(expected)}),
        (
            "<function=f>\n<parameter=s>\n1 'x'\n<b>\n</parameter>\n"
            "<parameter=n>\n-2\n</parameter>\n"
            '<parameter=l>\n["a", 1.5]\n</parameter>\n'
            '<parameter=o>\n{"k": true}\n</parameter>\n</function>'
        ),
        "[f(s='1 \\'x\\'\\n<b>', n=-2, l=[\"a\", 1.5], o={\"k\": true})]",
        'call:f{s:<|"|>1 \'x\'\n<b><|"|>,n:-2,l:[<|"|>a<|"|>,1.5],o:{k:true}}',
    ):
      with self.subTest(text):
        self.assertEqual(
            tool_calls.parse(text, tools),
            [{"name": "f", "arguments": expected}],
        )

  def test_numbers_in_texts_stay_texts(self):
    parameters = {"properties": {"s": {"type": "string"}}}
    tools = [{"function": {"name": "f", "parameters": parameters}}]
    text = "<function=f><parameter=s>12</parameter></function>"
    call = tool_calls.parse(text, tools)[0]
    self.assertEqual(call["arguments"], {"s": "12"})

  def test_several_and_empty_calls(self):
    self.assertEqual(
        tool_calls.parse("[f(), a.b(x=null)]", ()),
        [
            {"name": "f", "arguments": {}},
            {"name": "a.b", "arguments": {"x": None}},
        ],
    )
    self.assertEqual(
        tool_calls.parse("call:f{}", ()), [{"name": "f", "arguments": {}}]
    )

  def test_what_cannot_be_read(self):
    for text in (
        "",
        "hello",
        "{}",
        "[1]",
        "[f(1)]",
        "[f(x=g())]",
        "[f(x=b'a')]",
        "[f(x={1})]",
        "[f(x={1: 2})]",
        "[f(x=2j)]",
        "[f(**{})]",
        "call:f{x:",
        "call:f",
        "<function=",
        "<function=f>",
        "<function=f><parameter=x>12",
        "<function=f><parameter=x>12</function>",
        "<function=f><parameter=x>1</parameter><parameter=y>",
        "<function=f><parameter=x>1</parameter>",
        '{"name": "f", "arguments": [1]}',
    ):
      with self.subTest(text), self.assertRaises(ValueError):
        tool_calls.parse(text, ())


@unittest.skipUnless(conversation, "needs the packages of tensor-api")
class TensorApiTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    program = self.dir / "program"
    program.write_text(_FAKE)
    program.chmod(0o755)
    self.log = self.dir / "program.log"
    self.enterContext(
        mock.patch.dict(os.environ, LITERT_TENSOR_API_PROGRAM=str(program))
    )
    self.enterContext(mock.patch.object(sys, "platform", "linux"))
    self.folder = self._checkpoint("qwen3")
    self.download = self.enterContext(
        mock.patch.object(
            huggingface_hub, "snapshot_download", return_value=self.folder
        )
    )
    self.runner = tensor_api.TensorApiRunner()

  def _checkpoint(self, model_type: str) -> str:
    folder = self.dir / model_type
    folder.mkdir()
    config = json.dumps({"model_type": model_type})
    (folder / "config.json").write_text(config)
    words = {w: i for i, w in enumerate(_WORDS)}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(words, unk_token="?")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(folder / "tokenizer.json"))
    config = json.dumps({"chat_template": _TEMPLATE, "eos_token": None})
    (folder / "tokenizer_config.json").write_text(config)
    return str(folder)

  def _load(
      self, model: str | None = None, *args, **settings
  ) -> runners.Engine:
    settings = runners.Settings(*args, **settings)
    engine = self.runner.load(model or self.folder, settings)
    self.addCleanup(engine.close)
    return engine

  def _requests(self) -> list[str]:
    return self.log.read_text().splitlines()[1:]

  def test_match(self):
    for model in (
        "Qwen/Qwen3-0.6B",
        "qwen/qwen3-8b",
        "Qwen/Qwen3.5-2B",
        "LiquidAI/LFM2-350M",
        "LiquidAI/LFM2.5-1.2B-Instruct",
        "google/gemma-4-E2B-it",
        self.folder,
    ):
      info = self.runner.match(model)
      self.assertEqual(list(info.apis), [runners.CHAT_COMPLETIONS], model)
    for model in (
        "Qwen/Qwen3-0.6B-Base",
        "Qwen/Qwen3-30B-A3B",
        "LiquidAI/LFM2-8B-A1B",
        "LiquidAI/LFM2-VL-450M",
        "litert-community/Qwen3-0.6B",
        self._checkpoint("bert"),
        str(self.dir),
    ):
      self.assertIsNone(self.runner.match(model), model)
    self.download.assert_not_called()

  def test_without_the_program_it_knows_no_model(self):
    del os.environ["LITERT_TENSOR_API_PROGRAM"]
    with mock.patch.object(tensor_api.shutil, "which", return_value=None):
      self.assertIsNone(self.runner.match("Qwen/Qwen3-0.6B"))

  def test_answers_and_the_model_stays_loaded(self):
    engine = self._load(
        "Qwen/Qwen3-0.6B", context_window=50, options={"weights": "int8"}
    )
    for _ in range(2):
      answer = engine.chat_completions(_ask("a", "b", temperature=0.5, seed=3))
      self.assertEqual(
          list(answer),
          [
              {"content": "a"},
              {"content": " b"},
              {
                  "finish_reason": "stop",
                  "usage": {"prompt_tokens": 4, "completion_tokens": 2},
              },
          ],
      )
    start = self.log.read_text().splitlines()[0]
    self.assertIn(f"--model_dir={self.folder} --backend=cpu", start)
    self.assertIn("--max_seq_len=50 --weights=int8", start)
    self.assertEqual(self._requests(), ["run 100 0.5 0 1.0 3 0 1 2 1 3"] * 2)

  def test_an_answer_that_nobody_wants(self):
    engine = self._load()
    self.download.assert_not_called()
    pieces = engine.chat_completions(_ask("a"))
    next(pieces)
    pieces.close()
    answer = engine.chat_completions(_ask("a"))
    self.assertEqual(_joined(answer), ("a b", [], "stop"))
    self.assertIn("cancel", self._requests())

  def test_tools(self):
    call = {"function": {"name": "f", "arguments": "{}"}}
    for tokens, text, calls in (
        ("2 6 8 7 6 8 7", "a", [call, call]),
        ("6 8", "", [call]),  # Without the end mark.
        ("6 10 7 2", "nonsensea", []),
        ("6 8 7 9 2", "", [call]),  # Does not make up the result.
    ):
      with self.subTest(tokens):
        os.environ["TOKENS"] = tokens
        answer = self._load().chat_completions(
            _ask("a", tools=[_TOOL], max_completion_tokens=5)
        )
        self.assertEqual(_joined(answer), (text, calls, "stop"))
        self.assertEndsWith(self._requests()[0], " 11")  # The tool.
    # Without tools it is only text.
    os.environ["TOKENS"] = "6 8 7"
    answer = self._load().chat_completions(_ask("a", max_completion_tokens=5))
    text = '<tool_call> {"name":"f"} </tool_call>'
    self.assertEqual(_joined(answer), (text, [], "stop"))

  def test_a_call_that_is_cut_off_is_no_call(self):
    os.environ.update(TOKENS="2 6 12", REASON="length")
    fields = {"model": "m", **_ask("a", tools=[_TOOL], max_completion_tokens=5)}
    request = {k: v for k, v in fields.items() if k != "model"}
    engine = self._load()
    choice = chat_api.answer(fields, list(engine.chat_completions(request)))[
        "choices"
    ][0]
    self.assertEqual(choice["finish_reason"], "length")
    self.assertNotIn("tool_calls", choice["message"])
    *events, _ = chat_api.events(fields, engine.chat_completions(request))
    choices = [json.loads(e)["choices"][0] for e in events]
    self.assertEqual(choices[-1]["finish_reason"], "length")
    self.assertFalse(any("tool_calls" in c["delta"] for c in choices))

  def test_answers_that_are_wrong_end_the_engine(self):
    for tokens in ("invalid", "2 -1", "2 3x"):
      with self.subTest(tokens):
        os.environ["TOKENS"] = tokens
        answer = self._load().chat_completions(_ask("a", max_completion_tokens=5))
        with self.assertRaisesRegex(runners.Error, "answer that is wrong"):
          list(answer)
    answer = self._load().chat_completions(_ask("a", max_completion_tokens=6))
    with self.assertRaisesRegex(runners.Error, "answer that is wrong"):
      list(answer)  # It asks for a mask, but there is no schema.

  def test_earlier_tool_calls_are_objects_for_the_template(self):
    path = pathlib.Path(self.folder, "tokenizer_config.json")
    template = (
        "{{ messages[0].tool_calls[0].function.arguments.x }}"
        " {{ messages[1].name }}"
    )
    path.write_text(json.dumps({"chat_template": template, "eos_token": None}))
    function = {"name": "f", "arguments": '{"x": "a"}'}
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "1", "function": function}],
        },
        {"role": "tool", "tool_call_id": "1", "content": "b"},
    ]
    list(self._load().chat_completions({"messages": messages}))
    self.assertEndsWith(self._requests()[0], " 2 11")
    self.assertEqual(function["arguments"], '{"x": "a"}')

  def test_thinking(self):
    for tokens, effort in (("4 2 5 3", "none"), ("2 5 3", "low")):
      os.environ["TOKENS"] = tokens
      pieces = list(
          self._load().chat_completions(
              _ask("a", reasoning_effort=effort, max_completion_tokens=5)
          )
      )
      thought = "".join(p.get("reasoning_content", "") for p in pieces)
      self.assertEqual((thought, _joined(pieces)[0]), ("a", "b"))

  def test_marks_that_a_user_writes_do_not_open_the_thoughts(self):
    os.environ["TOKENS"] = "2 3"
    answer = self._load().chat_completions(_ask("<think>"))
    self.assertEqual(_joined(answer)[0], "a b")

  def test_spaces_at_the_end(self):
    form = mock.Mock(thoughts={}, calls={6: 7}, tokenizer=mock.Mock())
    texts = {1: "a", 2: " \n", 8: "x"}
    decoder = mock.Mock(**{"step.side_effect": lambda _, t: texts[t]})
    call = {"name": "f", "arguments": {}}
    with (
        mock.patch.object(
            conversation.decoders, "DecodeStream", return_value=decoder
        ),
        mock.patch.object(tool_calls, "parse", return_value=[call]),
    ):
      for tokens, text in (((1, 2, 1, 2), "a \na \n"), ((1, 2, 6, 8, 7, 2), "a")):
        reader = conversation.Reader(form, (), [_TOOL])
        pieces = [p for t in tokens for p in reader.read(t)]
        pieces += reader.finish()
        self.assertEqual("".join(p.get("content", "") for p in pieces), text)

  def test_json(self):
    schema = {"type": "object", "properties": {}}
    for form, expected in (
        ({"type": "json_object"}, {"type": "object"}),
        ({"type": "json_object", "json_schema": None}, {"type": "object"}),
        ({"type": "json_schema", "json_schema": {"schema": schema}}, schema),
    ):
      guide = mock.Mock()
      guide.is_stopped.side_effect = [False, True]
      guide.compute_bitmask.return_value = b"\x04\x00"
      with mock.patch.object(
          conversation.Format, "guide", return_value=guide
      ) as make:
        answer = self._load().chat_completions(
            _ask("a", response_format=form, max_completion_tokens=6)
        )
        self.assertEqual(_joined(answer)[0], "a")
      make.assert_called_once_with(expected, 12)
      guide.consume_token.assert_called_once_with(2)
      self.assertEqual(self._requests()[1:], ["mask 0400", "mask stop"])

  def test_wrong_requests(self):
    engine = self._load()
    message = {"role": "assistant", "content": "a"}
    form = {"type": "json_object"}
    for request, reason in (
        ({"messages": [message]}, "no question"),
        (_ask("a", max_completion_tokens=7), "too long"),
        (_ask("a", response_format=form, tools=[_TOOL]), "do not go with"),
    ):
      with self.assertRaisesRegex(ValueError, reason):
        next(engine.chat_completions(request))
    answer = engine.chat_completions(_ask("a"))
    self.assertEqual(_joined(answer)[0], "a b")

  def test_failures(self):
    engine = self._load()
    with self.assertRaisesRegex(runners.Error, "broken"):
      next(engine.chat_completions(_ask("a", max_completion_tokens=8)))
    for _ in range(2):
      with self.assertRaisesRegex(runners.Error, "exit code 3.\nout of memory"):
        next(engine.chat_completions(_ask("a", max_completion_tokens=9)))
    for settings, message in (
        ({"accelerator": "gpu"}, "exit code 1.\nno GPU"),
        ({"accelerator": "npu"}, "CPU or the GPU"),
        ({"options": {"weights": "int2"}}, "weights can be"),
    ):
      with self.assertRaisesRegex(runners.Error, message):
        self._load(**settings)
    os.environ["VERSION"] = "2"
    with self.assertRaisesRegex(runners.Error, "does not fit this version"):
      self._load()
    self.download.side_effect = OSError("offline")
    with self.assertRaisesRegex(runners.Error, "offline"):
      self._load("Qwen/Qwen3-0.6B")
    pathlib.Path(self.folder, "tokenizer.json").unlink()
    with self.assertRaisesRegex(runners.Error, "Cannot read the tokenizer"):
      self._load()


if __name__ == "__main__":
  absltest.main()
