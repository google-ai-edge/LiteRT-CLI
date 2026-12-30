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

"""Puts the pieces together that an `Engine` yields."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import io
from typing import Any
import wave

from litert_cli import runners


def text(pieces: Iterable[Mapping[str, Any]]) -> str:
  return "".join(p.get("text", "") for p in pieces).strip()


def wav(pieces: Iterable[Mapping[str, Any]]) -> bytes:
  """Returns the audio as a WAV file."""
  audio, rate = b"", 0
  for piece in pieces:
    audio += piece.get("audio", b"")
    rate = piece.get("sample_rate", rate)
  if not audio:
    raise runners.Error("The model gave no audio.")
  if not rate:
    raise runners.Error("The model did not give the sample_rate of its audio.")
  out = io.BytesIO()
  with wave.open(out, "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(rate)
    f.writeframes(audio)
  return out.getvalue()


def png(pieces: Iterable[Mapping[str, Any]]) -> bytes:
  images = [p["image"] for p in pieces if p.get("image")]
  if not images:
    raise runners.Error("The model gave no picture.")
  return images[-1]


def embeddings(
    pieces: Iterable[Mapping[str, Any]],
) -> tuple[list[list[float]], int]:
  """Returns the embedding vectors and total prompt tokens."""
  vectors: list[list[float]] = []
  prompt_tokens = 0
  for piece in pieces:
    vec = piece.get("embedding")
    if vec is not None:
      vectors.append([float(x) for x in vec])
    usage = piece.get("usage")
    if isinstance(usage, Mapping):
      prompt_tokens += int(usage.get("prompt_tokens") or 0)
  if not vectors:
    raise runners.Error("The model gave no embedding.")
  return vectors, prompt_tokens
