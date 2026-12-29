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

"""The language models that LiteRT-LM keeps, for `litert list` and `delete`.

LiteRT-LM has a folder of its own, by default ~/.litert-lm:

- models/<org--name>/ has the model and the files made when it runs. LiteRT-LM
  always calls the model model.litertlm, whatever its file was called before;
  the folder has the name. `litert-lm list` finds models in the same way.
- cache/huggingface/<org>/<name>/ has another hard link to a downloaded model.
  The space is only free when both are gone.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil

from litert_cli.commands import lm_hf


@dataclasses.dataclass(frozen=True)
class Model:
  """A language model in the folder of LiteRT-LM."""

  name: str
  path: pathlib.Path

  @property
  def size(self) -> int:
    """Bytes of the model and the files made when it runs."""
    return sum(
        f.stat().st_size for f in self.path.parent.rglob("*") if f.is_file()
    )


def _models_dir() -> pathlib.Path:
  return pathlib.Path(lm_hf.imported_path("x")).parents[1]


def find_all() -> list[Model]:
  """Returns all models by name."""
  return [
      Model(p.parent.name.replace("--", "/"), p)
      for p in sorted(_models_dir().glob("*/model.litertlm"))
  ]


def find(name: str) -> Model | None:
  """Returns the model of a name such as org/name, if there is one."""
  wanted = name.replace("--", "/")
  return next((m for m in find_all() if m.name == wanted), None)


def delete(model: Model) -> None:
  """Deletes a model with all links to it in the download cache.

  Args:
    model: One of the results of `find`.

  Raises:
    OSError: If something cannot be deleted.
  """
  cache = _models_dir().parent / "cache" / "huggingface"
  links = [
      f
      for f in cache.rglob("*.litertlm")
      if f.is_file() and os.path.samefile(f, model.path)
  ]
  shutil.rmtree(model.path.parent)
  for link in links:
    link.unlink()
    for folder in link.parents:
      if folder == cache or any(folder.iterdir()):
        break
      folder.rmdir()


def format_size(size: int) -> str:
  return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{size / 1e6:.1f} MB"
