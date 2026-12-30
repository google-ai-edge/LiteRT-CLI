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

"""Command Line Interface for executing LiteRT models.

This module provides the `litert run` command, which allows users to
execute TFLite models on either the local desktop or a connected Android device.

Key Features:
- Desktop Execution: Uses the LiteRT Python API (`CompiledModel`) to run
  inference locally. It automatically inspects the model signature,
  generates appropriate dummy input data, and prints the output tensor
  statistics.
- Android Execution: Seamlessly pushes the model and the compiled `run_model`
  binary to an attached Android device via `adb`, and executes it remotely.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import textwrap

import click
from click import core
from litert_cli.core import constants
from litert_cli.core import utils


@click.command(
    "run",
    help=textwrap.dedent("""\
        Run LiteRT models locally or on device.

        MODEL: Path to the LiteRT model (.tflite) or a Model Reference (e.g., nvidia/parakeet-ctc-0.6b).
        For a language model: a .litertlm file, a name in `litert lm list`, or a Hugging Face repo id.

        Examples:

          1. Run on desktop (CPU) with dummy inputs:

            $ litert run model.tflite

          2. Run on desktop with GPU acceleration:

            $ litert run model.tflite --gpu

          3. Run with custom inputs (path or literal):

            $ litert run model.tflite --input image.jpg

            OR with named inputs:

            $ litert run model.tflite --input in1=1.0 --input in2=image.jpg

          4. Run on an attached Android device:

            $ litert run model.tflite --android

          5. Run on Android with GPU acceleration:

            $ litert run model.tflite --android --gpu

          6. Benchmark execution with 10 iterations:

            $ litert run model.tflite --iterations 10

          7. Print detailed tensor outputs:

            $ litert run model.tflite --print-tensors --sample-size 10

          8. Run with multiple accelerators (npu -> gpu -> cpu fallback):

            $ litert run model.tflite --npu --gpu --cpu

            OR explicitly:

            $ litert run model.tflite --accelerator npu,gpu,cpu

          9. Chat with a language model, or ask it once:

            $ litert run litert-community/gemma-4-E2B-it-litert-lm

            $ litert run model.litertlm --prompt "What is the capital of France?"

          10. Run a speech or image model that a runner knows (experimental):

            $ litert run litert-community/whisper-tiny --input speech.wav

            $ litert run litert-community/Kokoro-82M --prompt "Hello!"

          A chat model of a runner chats without --prompt, as in 9.
        """),
)
@click.argument("model", type=str)
@click.option(
    "--input",
    "inputs",
    multiple=True,
    help=(
        "Input data for the model. Can be a literal array (e.g. '[1,2]'), "
        "a path to an image/npy/raw file. "
        "You can specify multiple inputs using format: --input name=value "
        "or just --input value if the model has only one input."
    ),
)
@click.option(
    "--prompt",
    help=(
        "Text for a language model, or what a model should say or draw. Without"
        " it, a language model starts a chat."
    ),
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    help="File for speech or a picture that the model makes.",
)
@click.option(
    "--model-params",
    "model_params",
    multiple=True,
    help="Model specific parameters in format key=value.",
)
@click.option(
    "--model-help",
    is_flag=True,
    default=False,
    help="Show help specific to the matched model plugin.",
)
@click.option(
    "--desktop",
    "target",
    flag_value="desktop",
    default=True,
    help="Target desktop platform to run (Default).",
)
@click.option(
    "--android",
    "target",
    flag_value="android",
    help="Target Android platform to run.",
)
@click.option(
    "--accelerator",
    type=str,
    help="Comma-separated list of hardware accelerators (e.g. npu,gpu,cpu).",
)
@click.option(
    "--cpu",
    is_flag=True,
    help="Use CPU accelerator.",
)
@click.option(
    "--gpu",
    is_flag=True,
    help="Use GPU accelerator.",
)
@click.option(
    "--npu",
    is_flag=True,
    help="Use NPU accelerator.",
)
@click.option(
    "--signature-index",
    type=int,
    default=0,
    help="Index of model signature to run. Default is 0.",
)
@click.option(
    "--iterations",
    type=int,
    default=1,
    help="Number of times to execute the model for benchmarking. Default is 1.",
)
@click.option(
    "--print-tensors",
    is_flag=True,
    default=False,
    help="Print output tensor values after execution.",
)
@click.option(
    "--sample-size",
    type=int,
    default=5,
    help="Number of sample elements to print from tensors. Default is 5.",
)
@click.option(
    "--labels",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Path to a label file (.txt or .json) for classification output.",
)
@click.pass_context
def run_cmd(
    ctx: click.Context,
    model: str,
    inputs: Sequence[str],
    prompt: str | None,
    output: str | None,
    model_params: Sequence[str],
    model_help: bool,
    target: str,
    accelerator: str | None,
    cpu: bool,
    gpu: bool,
    npu: bool,
    signature_index: int,
    iterations: int,
    print_tensors: bool,
    sample_size: int,
    labels: str | None = None,
) -> None:
  r"""Runs LiteRT models locally or on device.

  Args:
    ctx: Click context.
    model: Path to the LiteRT model (.tflite), or a language model.
    inputs: Tuple of input assignments (e.g., 'name=value' or just 'value').
    prompt: Text for a language, speech or image model.
    output: File for what a speech or image model makes.
    model_params: Model specific parameters.
    model_help: Show help specific to the matched model plugin.
    target: Execution target ('desktop' or 'android').
    accelerator: Hardware accelerator ('cpu', 'gpu', or 'npu').
    cpu: Use CPU accelerator.
    gpu: Use GPU accelerator.
    npu: Use NPU accelerator.
    signature_index: Index of model signature to run.
    iterations: Number of times to execute the model for benchmarking.
    print_tensors: Whether to print output tensor elements.
    sample_size: Number of sample elements to print from tensors.
  """
  # Resolve the order of accelerators
  from litert_cli.core import runtime  # pylint: disable=g-import-not-at-top

  accelerator = ",".join(
      runtime.parse_accelerators(accelerator, cpu=cpu, gpu=gpu, npu=npu)
  )

  # Quiet if default is true
  if constants.DEFAULT_QUIET:

    utils.enable_quiet_mode()

  # --- Model Reference and Cache Resolution ---
  from litert_cli.core import models as core_models  # pylint: disable=g-import-not-at-top

  resolved_model_path, resolved_hf_id = core_models.resolve_model_reference(
      model
  )

  if output == "":  # pylint: disable=g-explicit-bool-comparison
    raise click.UsageError("--output is empty.")
  match = None
  # A path is never for a runner; a model in the cache can be, also if its files
  # are .tflite.
  if not model.endswith(".tflite"):
    from litert_cli import runners  # pylint: disable=g-import-not-at-top

    utils.restore_stderr()  # For warnings about runners.
    match = runners.find(model)
    if constants.DEFAULT_QUIET:
      utils.enable_quiet_mode()

  if (
      resolved_model_path == model
      and not match
      and not model.endswith((".tflite", ".litertlm"))
  ):
    from litert_cli.commands import serve as serve_cmd  # pylint: disable=g-import-not-at-top

    utils.restore_stderr()
    try:
      catalog_repo = serve_cmd.resolve_catalog_ref(model)
      if catalog_repo != model:
        model = catalog_repo
        resolved_model_path, resolved_hf_id = (
            core_models.resolve_model_reference(model)
        )
        from litert_cli import runners  # pylint: disable=g-import-not-at-top

        match = runners.find(model)
    finally:
      if constants.DEFAULT_QUIET:
        utils.enable_quiet_mode()

  # A runner prints only its answer, so that it can go into a file or a pipe.
  if resolved_model_path != model and not match:
    click.echo(f"Resolved model '{model}' to '{resolved_model_path}'")

  # --- Plugin Dispatch Mechanism ---
  # Try to delegate to a model-specific plugin first.
  from litert_cli import models  # pylint: disable=g-import-not-at-top

  # Parse model-params into a dictionary
  parsed_model_params = {}
  if model_params:
    for p in model_params:
      if "=" in p:
        k, v = p.split("=", 1)
        parsed_model_params[k] = v

  # Pass the resolved hf_id as model_id to dispatch, and the actual file path
  # in kwargs
  plugin_result = models.dispatch_model_intent(
      intent="run",
      model_id=resolved_hf_id or str(model),
      inputs=inputs,
      model_help=model_help,
      model_params=parsed_model_params,
      target=target,
      accelerator=accelerator,
      model_path=resolved_model_path,  # Pass the actual file path here!
  )

  if plugin_result is not None:
    # If the plugin handled it or showed help, we exit
    return
  # ----------------------------------

  given = {
      p.opts[0]
      for p in ctx.command.params
      if p.name != "target"
      and ctx.get_parameter_source(p.name) is core.ParameterSource.COMMANDLINE
  }
  if target == "android":
    given.add("--android")
  flags = {"cpu": cpu, "gpu": gpu, "npu": npu}
  chosen = {name for name, is_set in flags.items() if is_set}
  if ctx.params["accelerator"]:
    chosen.update(accelerator.split(","))

  if match:
    wrong = [p for p in model_params or () if not p.partition("=")[1]]
    wrong += [p for p in model_params or () if p.startswith("=")]
    if wrong:
      raise click.UsageError(
          f"--model-params must be like name=value, not {wrong[0]!r}."
      )
    from litert_cli.commands.run import with_runner  # pylint: disable=g-import-not-at-top

    utils.restore_stderr()  # For messages of the runner.
    with_runner.run(
        match,
        model,
        inputs,
        prompt,
        output,
        sorted(chosen),
        parsed_model_params,
        given,
    )
    return
  if output is not None:
    raise click.UsageError("--output is for speech and image models.")

  from litert_cli.commands.run import language_model  # pylint: disable=g-import-not-at-top

  targets = tuple(chosen) if len(chosen) == 1 else ()
  reference = language_model.find(
      model, resolved_model_path, resolved_hf_id=resolved_hf_id, targets=targets
  )
  if reference is not None:
    utils.restore_stderr()  # For the messages of litert-lm.
    language_model.run(reference, prompt, sorted(chosen), given)
    return
  if prompt is not None:
    raise click.UsageError("--prompt is for language models. Use --input.")

  if not os.path.isfile(resolved_model_path):
    raise click.ClickException(
        f"Model file not found: {resolved_model_path} (not a local model file"
        " or a model reference; see `litert list`)."
    )

  if target == "desktop":
    from litert_cli.commands.run import desktop  # pylint: disable=g-import-not-at-top

    desktop.run_desktop(
        model_path=str(resolved_model_path),
        inputs=inputs,
        accelerator=accelerator,
        signature_index=signature_index,
        iterations=iterations,
        print_tensors=print_tensors,
        sample_size=sample_size,
        labels=labels,
    )
  elif target == "android":
    from litert_cli.commands.run import android  # pylint: disable=g-import-not-at-top

    if labels:
      raise click.UsageError("--labels is supported with --desktop only.")

    android.run_android(
        model_path=str(resolved_model_path),
        inputs=inputs,
        accelerator=accelerator,
        signature_index=signature_index,
        iterations=iterations,
        print_tensors=print_tensors,
        sample_size=sample_size,
    )
  else:
    click.secho(f"Target '{target}' is not yet supported.", fg="red")
