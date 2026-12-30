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

"""Runs language models (.litertlm) for `litert run`."""

from __future__ import annotations

from collections.abc import Collection, Sequence
import os
import pathlib

import click
from litert_cli.commands import catalog as catalog_cmd
from litert_cli.commands import lm_device
from litert_cli.commands import lm_hf
from litert_cli.commands import serve
from litert_cli.core import deps

# Parameters of `litert run` that language models have as well.
_PARAMETERS = frozenset(
    ("model", "--prompt", "--accelerator", "--cpu", "--gpu", "--npu")
)


def find(
    model: str,
    resolved_path: str,
    *,
    resolved_hf_id: str | None = None,
    targets: Collection[str] = (),
) -> str | None:
  """Returns what litert-lm can run of a model reference.

  Nothing is downloaded.

  Args:
    model: What the user gave to `litert run`.
    resolved_path: Its path if it is in the model cache, else `model`.

  Returns:
    A .litertlm file, the name of an imported model, or a Hugging Face repo id.
    None if it is none of them, such as a .tflite file.

  Raises:
    click.ClickException: If it is not clear which file is meant.
  """
  if resolved_path.endswith(".litertlm"):
    return resolved_path
  if os.path.isfile(resolved_path) or model.endswith(".tflite"):
    return None
  if resolved_path != model:
    # Got by `litert download`, or made in a subfolder by `litert lm run`.
    folder = pathlib.Path(resolved_path)
    files = list(folder.glob("*.litertlm")) or list(
        folder.glob("*/model.litertlm")
    )
    if files:
      sizes = {str(f.relative_to(folder)): f.stat().st_size for f in files}
      ram = lm_hf.physical_ram_bytes()
      selection = catalog_cmd.load_catalog().select_file(
          resolved_hf_id or model,
          sorted(sizes),
          sizes=sizes,
          targets=targets,
          ram_gb=ram / (1024**3) if ram else None,
      )
      if selection.file is None:
        raise click.ClickException(
            f"{resolved_path} has .litertlm files for certain chips. Give the"
            f" path of one: {', '.join(selection.candidates or sorted(sizes))}"
        )
      return os.path.join(resolved_path, selection.file)
  if lm_hf.is_imported(model) or lm_hf.looks_like_hf_repo(model):
    return model
  return None


def run(
    reference: str,
    prompt: str | None,
    accelerators: Sequence[str],
    parameters: Collection[str],
) -> None:
  """Runs a language model in place of this program.

  Args:
    reference: Result of `find`.
    prompt: Asked once. None starts a chat.
    accelerators: Those that the user chose, if any.
    parameters: Those of `litert run` that the user gave, such as "--gpu".

  Raises:
    click.ClickException: If the model cannot be run.
  """
  wrong = sorted(set(parameters) - _PARAMETERS)
  if wrong and lm_hf.looks_like_hf_repo(reference):
    raise click.UsageError(
        f"No runner knows {reference}, and {', '.join(wrong)} is not for"
        " language models."
    )
  if wrong:
    raise click.UsageError(
        f"{', '.join(wrong)}: not for language models. They have --prompt and one of"
        " --cpu, --gpu and --npu; `litert lm run --help` lists more."
    )
  if prompt == "":  # litert-lm would start a chat.  pylint: disable=g-explicit-bool-comparison
    raise click.UsageError("--prompt is empty.")
  if len(accelerators) > 1:
    raise click.UsageError("Choose one accelerator for a language model.")
  if reference.endswith(".litertlm") and not os.path.isfile(reference):
    raise click.ClickException(f"Model file not found: {reference}")
  if not os.path.isfile(reference):
    targets = (accelerators[0],) if accelerators else ()
    reference = serve.prepare_model(reference, targets=targets)
  deps.ensure_extra("lm")
  if not accelerators:
    accelerators = ["gpu"] if lm_device.choose([reference]) else []
  else:
    lm_device.warn_if_missing(accelerators[0])
  args = ["run"]
  if prompt is not None:
    args += ["--prompt", prompt]
  if accelerators:
    args += ["--backend", accelerators[0]]
  serve.run_litert_lm([*args, "--", reference])
