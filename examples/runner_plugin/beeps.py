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

"""The smallest runner: it reads a text aloud as beeps, one for each letter.

pip install ./examples/runner_plugin
litert run example/beeps --prompt "Hello"
litert serve example/beeps
"""

import math
import struct

from litert_cli import runners

_RATE = 16000  # Samples in a second.
_LENGTH = 1600  # Samples in a beep.


class Beeps(runners.Engine):
  """The loaded model. A real one would call its program or library here."""

  def audio_speech(self, request):
    for letter in request["input"]:
      step = 2 * math.pi * (200 + ord(letter) % 64 * 10) / _RATE
      beep = [int(8000 * math.sin(step * i)) for i in range(_LENGTH)]
      yield {
          "audio": struct.pack(f"<{_LENGTH}h", *beep),
          "sample_rate": _RATE,
      }


class BeepsRunner(runners.EngineRunner):
  """Knows one model."""

  api_version = 1

  def match(self, model):
    if model == "example/beeps":
      return runners.ModelInfo(apis={"audio_speech": ()})
    return None

  def load(self, model, settings):
    return Beeps()
