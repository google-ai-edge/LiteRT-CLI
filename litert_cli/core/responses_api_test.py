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

"""Tests for the OpenAI `/v1/responses` adapter."""

import json

from absl.testing import absltest
from litert_cli import runners
from litert_cli.core import responses_api


class ResponsesApiTest(absltest.TestCase):

  def test_to_chat_fields_maps_instructions_tools_and_items(self):
    chat = responses_api.to_chat_fields({
        "model": "m",
        "instructions": "Be brief.",
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Hi"}],
            },
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "add",
                "arguments": '{"a": 1}',
            },
            {"type": "function_call_output", "call_id": "c1", "output": "2"},
        ],
        "max_output_tokens": 64,
        "tools": [{"type": "function", "name": "add", "parameters": {}}],
        "tool_choice": {"type": "function", "name": "add"},
    })
    self.assertEqual(chat["max_completion_tokens"], 64)
    self.assertEqual(
        chat["messages"][0], {"role": "system", "content": "Be brief."}
    )
    self.assertEqual(
        chat["messages"][2]["tool_calls"][0]["function"]["name"], "add"
    )
    self.assertEqual(
        chat["messages"][3],
        {"role": "tool", "tool_call_id": "c1", "content": "2"},
    )
    self.assertEqual(chat["tools"][0]["function"]["name"], "add")
    self.assertEqual(chat["tool_choice"]["function"]["name"], "add")

    with self.assertRaises(ValueError):
      responses_api.to_chat_fields({"model": "m"})

  def test_events_with_tool_call_and_failure(self):
    evs = list(
        responses_api.events(
            "m",
            iter([
                {"content": "ok"},
                {
                    "tool_calls": [{
                        "id": "c1",
                        "function": {"name": "add", "arguments": '{"a":1}'},
                    }]
                },
            ]),
        )
    )
    kinds = [k for k, _ in evs]
    self.assertIn("response.created", kinds)
    self.assertIn("response.output_text.delta", kinds)
    self.assertIn("response.function_call_arguments.done", kinds)
    self.assertEqual(kinds[-1], "response.completed")
    final = json.loads(evs[-1][1])["response"]
    done_items = [
        json.loads(data)["item"]
        for k, data in evs
        if k == "response.output_item.done"
    ]
    self.assertEqual(final["output"], done_items)
    self.assertTrue(any(i["type"] == "function_call" for i in final["output"]))

    # Text -> tool call (no id) -> text gets fresh msg_id, no leaked text, and
    # preserves matching call_id in response.completed.
    interleaved = list(
        responses_api.events(
            "m",
            iter([
                {"content": "first"},
                {
                    "tool_calls": [
                        {"function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"content": "second"},
            ]),
        )
    )
    added = [
        json.loads(d)["item"]
        for k, d in interleaved
        if k == "response.output_item.added"
    ]
    completed = json.loads(interleaved[-1][1])["response"]
    self.assertLen(completed["output"], 3)
    self.assertNotEqual(
        completed["output"][0]["id"], completed["output"][2]["id"]
    )
    self.assertEqual(completed["output"][0]["content"][0]["text"], "first")
    self.assertEqual(completed["output"][2]["content"][0]["text"], "second")
    self.assertEqual(completed["output"][1]["call_id"], added[1]["call_id"])
    self.assertEqual(completed["output"][1]["id"], added[1]["id"])
    self.assertEqual(completed["output_text"], "firstsecond")

    # Empty stream emits no spurious message item.
    empty_evs = list(responses_api.events("m", iter([])))
    empty_final = json.loads(empty_evs[-1][1])["response"]
    self.assertEqual(empty_final["output"], [])
    self.assertEqual(empty_final["output_text"], "")

    # finish_reason="length" emits response.incomplete with incomplete_details.
    inc_evs = list(
        responses_api.events(
            "m", iter([{"content": "cut", "finish_reason": "length"}])
        )
    )
    self.assertEqual(inc_evs[-1][0], "response.incomplete")
    inc_resp = json.loads(inc_evs[-1][1])["response"]
    self.assertEqual(inc_resp["status"], "incomplete")
    self.assertEqual(
        inc_resp["incomplete_details"], {"reason": "max_output_tokens"}
    )

  def test_text_format_and_stateless_rejections(self):
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    chat = responses_api.to_chat_fields({
        "model": "m",
        "input": "hi",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "out",
                "schema": schema,
                "strict": True,
            }
        },
    })
    self.assertEqual(
        chat["response_format"],
        {
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": schema, "strict": True},
        },
    )
    self.assertEqual(
        responses_api.to_chat_fields({
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "json_object"}},
        })["response_format"],
        {"type": "json_object"},
    )
    for bad in (
        {"model": "m", "input": "hi", "previous_response_id": "resp_1"},
        {"model": "m", "input": [{"type": "item_reference", "id": "item_1"}]},
        {"model": "m", "input": [{"type": "reasoning", "summary": []}]},
        {"model": "m", "input": [{"content": "hi"}]},
        {
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "unknown"}},
        },
    ):
      with self.subTest(bad):
        with self.assertRaises(ValueError):
          responses_api.to_chat_fields(bad)

    def failing():
      yield {"content": "hi"}
      raise runners.Error("boom")

    fevs = list(responses_api.events("m", failing()))
    self.assertEqual(fevs[-1][0], "response.failed")


if __name__ == "__main__":
  absltest.main()
