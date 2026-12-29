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

"""Example of a runner: English speech recognition with two .tflite files.

pip install ./examples/runner_plugin
litert run litert-community/wav2vec2-base-960h-LiteRT --input speech.wav
"""

import io
import wave

import huggingface_hub
from litert_cli.core import runners
import numpy as np

_REPO = "litert-community/wav2vec2-base-960h-LiteRT"
_REVISION = "922f4df4668e64a12eb53943cadde3b7c7fb18a0"
_FILES = ("w2v2_asr_frontend_fp16.tflite", "w2v2_asr_head_fp16.tflite")
_RATE = 16000
_WINDOW = 16 * _RATE  # Samples that the model reads at once.


def _samples(sound: bytes) -> np.ndarray:
  """Returns the samples of a WAV file, from -1 to 1."""
  try:
    with wave.open(io.BytesIO(sound)) as f:
      form = (f.getframerate(), f.getnchannels(), f.getsampwidth())
      data = f.readframes(f.getnframes())
  except (EOFError, wave.Error) as e:
    raise ValueError(f"Not a WAV file: {e}") from e
  if form != (_RATE, 1, 2):
    raise ValueError("The WAV file must have 16 kHz, one channel and 16 bits.")
  return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


class Wav2Vec2(runners.Model):
  """The loaded model."""

  def __init__(self, paths: list[str], tokens: list[str]):
    from ai_edge_litert import interpreter  # Slow, so not when `match` runs.

    self._graphs = [interpreter.Interpreter(model_path=p) for p in paths]
    for graph in self._graphs:
      graph.allocate_tensors()
    self._tokens = tokens

  def _letters(self, samples: np.ndarray) -> str:
    """Returns what is said in up to one window."""
    if len(samples) < 400:  # Too short for one letter.
      return ""
    value = np.zeros((1, _WINDOW), np.float32)
    value[0, : len(samples)] = samples
    for graph in self._graphs:
      graph.set_tensor(graph.get_input_details()[0]["index"], value)
      graph.invoke()
      value = graph.get_tensor(graph.get_output_details()[0]["index"])
    best = value[0, : len(samples) // 320].argmax(-1)  # 50 a second.
    changed = np.append(True, best[1:] != best[:-1])
    return "".join(self._tokens[i] for i in best[changed] if i)

  def run(self, inputs: runners.Inputs) -> runners.Outputs:
    if inputs.options:
      raise ValueError("This model has no options.")
    samples = _samples(inputs.audio or b"")
    parts = [
        self._letters(samples[i : i + _WINDOW])
        for i in range(0, len(samples), _WINDOW)
    ]
    return runners.Outputs(text=" ".join("|".join(parts).split("|")).strip())


class Wav2Vec2Runner(runners.Runner):
  """Knows one model."""

  def match(self, model: str) -> str | None:
    return runners.TRANSCRIPTION if model == _REPO else None

  def load(self, model: str, accelerator: str | None = None) -> runners.Model:
    if accelerator not in (None, "cpu"):
      raise runners.Error("This runner only uses the CPU.")
    try:
      paths = [
          huggingface_hub.hf_hub_download(_REPO, f, revision=_REVISION)
          for f in (*_FILES, "tokens.txt")
      ]
    except Exception as e:
      raise runners.Error(f"Could not download {_REPO}: {e}") from e
    with open(paths[-1], encoding="utf-8") as f:
      return Wav2Vec2(paths[:-1], f.read().split("\n"))
