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

"""Command to inspect the curated model catalog and resolve model files."""

from __future__ import annotations

import http.client
import math
import sys

import click
from litert_cli.core import catalog
from litert_cli.core import report


def _load(path: str | None, url: str | None) -> catalog.Catalog:
  if path is not None and url is not None:
    raise click.UsageError(
        "Pass at most one of --catalog-path and --catalog-url."
    )
  if path is not None and not path.strip():
    raise click.BadParameter("must not be empty.", param_hint="--catalog-path")
  if url is not None and not url.strip():
    raise click.BadParameter("must not be empty.", param_hint="--catalog-url")
  try:
    if path is not None:
      return catalog.load(path=path)
    if url is not None:
      return catalog.load(url=url, strict=True)
    return catalog.load()
  except (OSError, ValueError, http.client.HTTPException) as e:
    raise click.ClickException(f"Could not load catalog: {e}") from e


def load_catalog(
    path: str | None = None, url: str | None = None
) -> catalog.Catalog:
  """Loads the catalog, translating validation and I/O errors for Click."""
  return _load(path, url)


def _check_ram_gb(ram_gb: float | None) -> None:
  if ram_gb is not None and (not math.isfinite(ram_gb) or ram_gb <= 0):
    raise click.BadParameter(
        "must be a finite positive number.", param_hint="'--ram-gb'"
    )


@report.supports_json
@click.group(
    "catalog",
    help="Inspect curated models and resolve default files (experimental).",
)
def catalog_cmd() -> None:
  """Inspect curated models and resolve default files (experimental)."""


@catalog_cmd.command("models")
@click.option(
    "--task",
    type=click.Choice(["chat", "asr", "tts", "embed", "image"]),
    default=None,
    help="Only show models for this task.",
)
@click.option(
    "--verified",
    is_flag=True,
    help="Only show models with recorded verified platforms.",
)
@click.option(
    "--target",
    default=None,
    help=(
        "Only show models with a variant supporting this target (e.g. cpu,"
        " metal)."
    ),
)
@click.option(
    "--catalog-path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Path to a models.json file.",
)
@click.option("--catalog-url", default=None, help="URL of a models.json file.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON.")
def models_cmd(
    task: str | None,
    verified: bool,
    target: str | None,
    catalog_path: str | None,
    catalog_url: str | None,
    as_json: bool,
) -> None:
  """Lists curated models from the catalog."""
  cat = _load(catalog_path, catalog_url)
  entries = cat.list(task=task, verified_only=verified, target=target)
  reporter = report.get()
  if as_json or reporter.json_mode:
    reporter.json_mode = True
    reporter.emit(
        cat.schema,
        {
            "updated": cat.updated,
            "source": cat.source,
            "models": [e.to_dict() for e in entries],
        },
    )
    return
  if not entries:
    reporter.echo("No catalog models match the given filters.")
    return
  reporter.echo(
      f"{len(entries)} model(s) in catalog"
      f" ({cat.updated or 'undated'}, source={cat.source}):\n"
  )
  for entry in entries:
    default_v = (
        cat.pick_variant(entry, targets=(target,)) if target else None
    ) or entry.variants[0]
    size_s = (
        f"{default_v.size_gb:.2f} GB" if default_v.size_gb is not None else "?"
    )
    platforms = ",".join(sorted(entry.verified_on)) or "unverified"
    reporter.echo(
        f"  {entry.id:<24} {entry.task:<6} {size_s:>8}  [{platforms}]"
        f"  {default_v.file}"
    )
    if entry.summary:
      reporter.echo(f"    {entry.summary}")


@catalog_cmd.command("resolve")
@click.argument("ref")
@click.option(
    "--file",
    "files",
    multiple=True,
    help="Candidate filename in the repo (repeatable).",
)
@click.option(
    "--target",
    "targets",
    multiple=True,
    help="Available hardware target, e.g. cpu or metal (repeatable).",
)
@click.option(
    "--ram-gb",
    type=float,
    default=None,
    help="Host memory in GiB for variant filtering.",
)
@click.option(
    "--quant",
    default=None,
    help="Preferred quantization (e.g. int4, int8, q2).",
)
@click.option(
    "--catalog-path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Path to a models.json file.",
)
@click.option("--catalog-url", default=None, help="URL of a models.json file.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON.")
def resolve_cmd(
    ref: str,
    files: tuple[str, ...],
    targets: tuple[str, ...],
    ram_gb: float | None,
    quant: str | None,
    catalog_path: str | None,
    catalog_url: str | None,
    as_json: bool,
) -> None:
  """Chooses the default file for a model id, alias, or Hugging Face repo."""
  _check_ram_gb(ram_gb)
  cat = _load(catalog_path, catalog_url)
  selection = cat.select_file(
      ref, files, targets=targets, ram_gb=ram_gb, quant=quant
  )
  reporter = report.get()
  if not selection.file:
    click.echo(f"ambiguous: {selection.reason}", err=True)
    for candidate in selection.candidates:
      click.echo(f"  - {candidate}", err=True)
    sys.exit(1)
  if as_json or reporter.json_mode:
    reporter.json_mode = True
    reporter.emit(f"{cat.schema}.resolve", selection.to_dict())
    return
  reporter.echo(f"{selection.file}  ({selection.source}: {selection.reason})")
