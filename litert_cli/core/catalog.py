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

"""Minimal, portable model catalog and multi-file selector (experimental).

Kept strictly on the Python standard library (with no repository-internal
imports) so the same module and `models.json` schema (`litert.catalog.v0.1`) can
be shared directly across LiteRT CLI distributions.

Resolution uses two tiers:
  1. Curated catalog: ordered `variants` filtered by target hardware, quant,
     available files, and system RAM. Only entries with `verified_on` platforms
     are considered verified.
  2. Filename heuristic: for repos outside the catalog, drops chip- and
     browser-specific builds, picks a base stem when all others are suffixes,
     avoids narrow GPU/experimental builds and files larger than half of RAM,
     and prefers 8-bit over 4-bit weights.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import dataclasses
import http.client
import json
import math
import os
import pathlib
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = "litert.catalog.v0.1"
VALID_TASKS = frozenset({"chat", "asr", "tts", "embed", "image"})
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_CATALOG_BYTES = 10 * 1024 * 1024
_ALLOWED_SCHEMES = frozenset({"https", "http", "file"})
_HTTP_SCHEMES = frozenset({"https", "http"})

# Env vars for overriding the bundled catalog snapshot.
CATALOG_PATH_ENV = "LITERT_CATALOG_PATH"
CATALOG_URL_ENV = "LITERT_CATALOG_URL"

# In the names of .litertlm files that only run on certain chips or in browsers.
_SPECIAL_BUILD = re.compile(
    r"google_tensor|qualcomm|mediatek|intel|coreai|npu|[-_.](web|(sm|qcs|mt)\d{4})",
    re.IGNORECASE,
)
# In the names of files that only run on a GPU, or are experimental.
_NARROW_BUILD = re.compile(r"[-_.]gpu|^experimental/", re.IGNORECASE)
# In the names of files with 8-bit and 4-bit weights, preferred order.
_WEIGHTS = tuple(
    re.compile(rf"(int|wi|i|q){bits}(?!\d)", re.IGNORECASE) for bits in (8, 4)
)


@dataclasses.dataclass(frozen=True)
class Variant:
  """One downloadable artifact inside a model repo, ordered best-first."""

  file: str
  quant: str = ""
  targets: tuple[str, ...] = ()
  size_gb: float | None = None
  min_ram_gb: float | None = None
  runner: str | None = None

  def supports_targets(self, targets: Collection[str]) -> bool:
    if not targets or not self.targets:
      return True
    want = {t.lower() for t in targets}
    return any(t.lower() in want for t in self.targets)

  def to_dict(self) -> dict[str, object]:
    out: dict[str, object] = {"file": self.file}
    if self.quant:
      out["quant"] = self.quant
    if self.targets:
      out["targets"] = list(self.targets)
    if self.size_gb is not None:
      out["size_gb"] = self.size_gb
    if self.min_ram_gb is not None:
      out["min_ram_gb"] = self.min_ram_gb
    if self.runner:
      out["runner"] = self.runner
    return out


@dataclasses.dataclass(frozen=True)
class ModelEntry:
  """One curated model entry in `litert.catalog.v0.1`."""

  id: str
  name: str
  repo: str
  task: str
  variants: tuple[Variant, ...]
  aliases: tuple[str, ...] = ()
  capabilities: tuple[str, ...] = ()
  summary: str = ""
  verified_on: Mapping[str, str] = dataclasses.field(default_factory=dict)

  @property
  def verified(self) -> bool:
    return bool(self.verified_on)

  def to_dict(self) -> dict[str, object]:
    return {
        "id": self.id,
        "aliases": list(self.aliases),
        "name": self.name,
        "repo": self.repo,
        "task": self.task,
        "capabilities": list(self.capabilities),
        "summary": self.summary,
        "variants": [v.to_dict() for v in self.variants],
        "verified_on": dict(self.verified_on),
        "verified": self.verified,
    }


@dataclasses.dataclass(frozen=True)
class Selection:
  """Result of choosing one file for a model reference."""

  file: str | None
  source: str  # "catalog", "heuristic", or "ambiguous"
  reason: str
  model: ModelEntry | None = None
  variant: Variant | None = None
  candidates: tuple[str, ...] = ()

  def to_dict(self) -> dict[str, object]:
    out: dict[str, object] = {
        "file": self.file,
        "source": self.source,
        "reason": self.reason,
    }
    if self.model is not None:
      out["model_id"] = self.model.id
      out["repo"] = self.model.repo
      out["verified"] = self.model.verified
    if self.variant is not None:
      out["variant"] = self.variant.to_dict()
    if self.candidates:
      out["candidates"] = list(self.candidates)
    return out


def bundled_path() -> pathlib.Path:
  """Returns the path to the bundled `models.json` snapshot."""
  # Avoid `.resolve()` so symlinked runfiles stay inside the package tree.
  return pathlib.Path(os.path.abspath(__file__)).parent / "data" / "models.json"


def validate(data: object) -> list[str]:
  """Returns a list of schema validation errors (empty if valid)."""
  errors: list[str] = []
  if not isinstance(data, Mapping):
    return ["root must be a JSON object"]
  if data.get("schema") != SCHEMA:
    errors.append(f"schema must be {SCHEMA!r}, got {data.get('schema')!r}")
  updated = data.get("updated", "")
  if updated and (not isinstance(updated, str) or not _DATE_RE.match(updated)):
    errors.append(f"updated must be YYYY-MM-DD, got {updated!r}")
  models = data.get("models")
  if not isinstance(models, list):
    return errors + ["models must be a list"]

  seen_keys: dict[str, tuple[int, str]] = {}
  for idx, raw in enumerate(models):
    prefix = f"models[{idx}]"
    if not isinstance(raw, Mapping):
      errors.append(f"{prefix}: must be an object")
      continue
    mid = raw.get("id")
    if not isinstance(mid, str) or not mid.strip():
      errors.append(f"{prefix}: missing non-empty id")
      continue
    prefix = f"models[{mid}]"
    for field in ("name", "repo", "task"):
      val = raw.get(field)
      if not isinstance(val, str) or not val.strip():
        errors.append(f"{prefix}: missing non-empty {field}")
    task = raw.get("task")
    if isinstance(task, str) and task not in VALID_TASKS:
      errors.append(f"{prefix}: invalid task {task!r}")

    summary = raw.get("summary", "")
    if not isinstance(summary, str):
      errors.append(f"{prefix}: summary must be a string")

    capabilities = raw.get("capabilities", [])
    if not isinstance(capabilities, list) or not all(
        isinstance(c, str) and c.strip() for c in capabilities
    ):
      errors.append(f"{prefix}: capabilities must be a list of strings")

    aliases = raw.get("aliases", [])
    if not isinstance(aliases, list) or not all(
        isinstance(a, str) and a.strip() for a in aliases
    ):
      errors.append(f"{prefix}: aliases must be a list of strings")
      aliases = ()

    repo = raw.get("repo", "")
    for key in (
        mid,
        *aliases,
        *([repo] if isinstance(repo, str) and repo else ()),
    ):
      low = key.lower()
      prev = seen_keys.get(low)
      if prev is not None and prev[0] != idx:
        errors.append(
            f"{prefix}: duplicate lookup key {key!r} (also in {prev[1]!r})"
        )
      seen_keys[low] = (idx, mid)

    variants = raw.get("variants")
    if not isinstance(variants, list) or not variants:
      errors.append(f"{prefix}: variants must be a non-empty list")
    else:
      seen_files: set[str] = set()
      for v_idx, v in enumerate(variants):
        vp = f"{prefix}.variants[{v_idx}]"
        if not isinstance(v, Mapping):
          errors.append(f"{vp}: must be an object")
          continue
        fname = v.get("file")
        if not isinstance(fname, str) or not fname.strip():
          errors.append(f"{vp}: missing non-empty file")
        elif (
            fname.startswith(("/", "\\"))
            or "\\" in fname
            or os.path.isabs(fname)
            or ".." in pathlib.PurePosixPath(fname).parts
        ):
          errors.append(f"{vp}: unsafe file path {fname!r}")
        elif fname in seen_files:
          errors.append(f"{vp}: duplicate file {fname!r}")
        else:
          seen_files.add(fname)
        quant = v.get("quant", "")
        if not isinstance(quant, str):
          errors.append(f"{vp}: quant must be a string")
        runner = v.get("runner")
        if runner is not None and (
            not isinstance(runner, str) or not runner.strip()
        ):
          errors.append(f"{vp}: runner must be a non-empty string or null")
        targets = v.get("targets", [])
        if not isinstance(targets, list) or not all(
            isinstance(t, str) and t.strip() for t in targets
        ):
          errors.append(f"{vp}: targets must be a list of strings")
        for num_field in ("size_gb", "min_ram_gb"):
          nv = v.get(num_field)
          if nv is not None and (
              isinstance(nv, bool)
              or not isinstance(nv, (int, float))
              or (isinstance(nv, float) and not math.isfinite(nv))
              or nv < 0
          ):
            errors.append(
                f"{vp}: {num_field} must be a finite non-negative number"
            )

    verified_on = raw.get("verified_on", {})
    if not isinstance(verified_on, Mapping):
      errors.append(f"{prefix}: verified_on must be an object")
    else:
      for plat, date_str in verified_on.items():
        if not isinstance(plat, str) or not plat.strip():
          errors.append(f"{prefix}: verified_on key must be a non-empty string")
        if not isinstance(date_str, str) or not _DATE_RE.match(date_str):
          errors.append(
              f"{prefix}: verified_on[{plat!r}] must be YYYY-MM-DD, got"
              f" {date_str!r}"
          )
  return errors


def _parse(data: Mapping[str, object]) -> Catalog:
  errors = validate(data)
  if errors:
    raise ValueError("invalid catalog: " + "; ".join(errors[:5]))
  entries: list[ModelEntry] = []
  for raw in data["models"]:  # type: ignore[index]
    variants = tuple(
        Variant(
            file=v["file"],
            quant=v.get("quant", ""),
            targets=tuple(v.get("targets", ())),
            size_gb=v.get("size_gb"),
            min_ram_gb=v.get("min_ram_gb"),
            runner=v.get("runner"),
        )
        for v in raw["variants"]
    )
    entries.append(
        ModelEntry(
            id=raw["id"],
            name=raw["name"],
            repo=raw["repo"],
            task=raw["task"],
            variants=variants,
            aliases=tuple(raw.get("aliases", ())),
            capabilities=tuple(raw.get("capabilities", ())),
            summary=raw.get("summary", ""),
            verified_on=dict(raw.get("verified_on", {})),
        )
    )
  return Catalog(
      models=tuple(entries),
      updated=str(data.get("updated", "")),
      schema=str(data.get("schema", SCHEMA)),
  )


def general_files(
    files: Sequence[str],
    sizes: Mapping[str, int] | None = None,
    *,
    ram_gb: float | None = None,
) -> list[str]:
  """Chooses the best general `.litertlm` file using filename heuristics.

  Fallback policy when a repo is not in the curated catalog:
    - Excludes chip- and browser-specific builds when others exist.
    - If one shortest `<stem>.litertlm` is a prefix of every remaining file
      (e.g. `model.litertlm` and `model-gpu.litertlm`), returns it.
    - Otherwise avoids narrow GPU/experimental builds and files larger than half
      of RAM (if `ram_gb` and `sizes` are provided), then prefers 8-bit over
      4-bit weights.

  Returns:
    A 1-element list with the chosen file, or all files if every file is
    chip- or browser-specific (or `[]` when `files` is empty).
  """
  if not files:
    return []
  general = [f for f in files if not _SPECIAL_BUILD.search(f)]
  if not general:
    return list(files)
  shortest = min(general, key=len)
  stem = shortest.removesuffix(".litertlm")
  if shortest.endswith(".litertlm") and all(
      f.startswith(stem) for f in general
  ):
    return [shortest]
  sizes = sizes or {}
  general = [f for f in general if not _NARROW_BUILD.search(f)] or general
  if ram_gb is not None and ram_gb > 0:
    limit = (ram_gb * (1024**3)) / 2
    fitting = [f for f in general if sizes.get(f, 0) <= limit]
    general = fitting or [min(general, key=lambda f: sizes.get(f, sys.maxsize))]

  def _rank(file: str) -> tuple[int, int, str]:
    found = (i for i, bits in enumerate(_WEIGHTS) if bits.search(file))
    return next(found, len(_WEIGHTS)), len(file), file

  return [min(general, key=_rank)]


class Catalog:
  """In-memory view of a `litert.catalog.v0.1` snapshot."""

  def __init__(
      self,
      models: Sequence[ModelEntry],
      *,
      updated: str = "",
      schema: str = SCHEMA,
      source: str = "bundled",
  ) -> None:
    self.models = tuple(models)
    self.updated = updated
    self.schema = schema
    self.source = source
    self._index: dict[str, ModelEntry] = {}
    for entry in self.models:
      for key in (entry.id, *entry.aliases, entry.repo):
        self._index[key.lower()] = entry

  def get(self, ref: str) -> ModelEntry | None:
    """Looks up a model by id, alias, or HF repo (case-insensitive)."""
    return self._index.get(ref.strip().lower())

  def list(
      self,
      *,
      task: str | None = None,
      verified_only: bool = False,
      target: str | None = None,
  ) -> list[ModelEntry]:
    """Lists models filtered by optional task, verification, and target."""
    targets = (target,) if target else ()
    out: list[ModelEntry] = []
    for entry in self.models:
      if task and entry.task != task:
        continue
      if verified_only and not entry.verified:
        continue
      if targets and not any(
          v.supports_targets(targets) for v in entry.variants
      ):
        continue
      out.append(entry)
    return out

  def pick_variant(
      self,
      entry: ModelEntry,
      *,
      targets: Collection[str] = (),
      ram_gb: float | None = None,
      quant: str | None = None,
      available_files: Collection[str] | None = None,
  ) -> Variant | None:
    """Picks the highest-priority variant matching the given constraints.

    Returns `None` if no variant matches `available_files`, `targets`, or
    `quant`. When `ram_gb` is set and no matching variant satisfies
    `min_ram_gb <= ram_gb`, falls back to the smallest matching variant instead
    of returning `None`.
    """
    avail = set(available_files) if available_files is not None else None
    candidates = [
        v
        for v in entry.variants
        if (avail is None or v.file in avail) and v.supports_targets(targets)
    ]
    if not candidates:
      return None
    if quant:
      want_q = quant.strip().lower()
      exact = [v for v in candidates if v.quant.lower() == want_q]
      matched = exact or [v for v in candidates if want_q in v.quant.lower()]
      if not matched:
        return None
      candidates = matched
    if ram_gb is not None and ram_gb > 0:
      fitting = [
          v
          for v in candidates
          if v.min_ram_gb is None or v.min_ram_gb <= ram_gb
      ]
      if fitting:
        return fitting[0]
      return min(
          candidates,
          key=lambda v: (
              v.min_ram_gb if v.min_ram_gb is not None else sys.maxsize,
              v.size_gb if v.size_gb is not None else sys.maxsize,
          ),
      )
    return candidates[0]

  def select_file(
      self,
      ref: str,
      files: Sequence[str] = (),
      *,
      sizes: Mapping[str, int] | None = None,
      targets: Collection[str] = (),
      ram_gb: float | None = None,
      quant: str | None = None,
  ) -> Selection:
    """Selects a file for `ref` using the curated catalog, then heuristics."""
    entry = self.get(ref)
    if entry is not None:
      avail = files if files else None
      chosen = self.pick_variant(
          entry,
          targets=targets,
          ram_gb=ram_gb,
          quant=quant,
          available_files=avail,
      )
      if chosen is not None:
        return Selection(
            file=chosen.file,
            source="catalog",
            reason=f"curated priority variant for {entry.id}",
            model=entry,
            variant=chosen,
        )
      avail_set = set(files)
      has_curated_file = not avail_set or any(
          v.file in avail_set for v in entry.variants
      )
      if has_curated_file:
        cands = tuple(
            v.file
            for v in entry.variants
            if not avail_set or v.file in avail_set
        )
        return Selection(
            file=None,
            source="ambiguous",
            reason=f"no curated variant of {entry.id} matches the constraints",
            model=entry,
            candidates=cands,
        )

    if not files:
      return Selection(
          file=None,
          source="ambiguous",
          reason=f"{ref!r} is not in the catalog and no files were provided",
      )
    picked = general_files(files, sizes, ram_gb=ram_gb)
    if len(picked) == 1:
      return Selection(
          file=picked[0],
          source="heuristic",
          reason=(
              f"chosen from {len(files)} file(s) by general-build heuristic"
              if len(files) > 1
              else "only file in repo"
          ),
          model=entry,
      )
    return Selection(
        file=None,
        source="ambiguous",
        reason=(
            "all files are for specific chips or browsers; pick one explicitly"
        ),
        model=entry,
        candidates=tuple(picked),
    )


def _load_file(path: pathlib.Path, source: str) -> Catalog:
  data = json.loads(path.read_text(encoding="utf-8"))
  cat = _parse(data)
  cat.source = source
  return cat


class _SameFamilyRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Prevents HTTP(S) redirects to non-HTTP schemes such as `file://`."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    src_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
    target_scheme = urllib.parse.urlsplit(newurl).scheme.lower()
    if target_scheme and target_scheme not in _HTTP_SCHEMES:
      raise urllib.error.URLError(
          f"disallowed redirect to scheme {target_scheme!r}"
      )
    if src_scheme == "https" and target_scheme == "http":
      raise urllib.error.URLError("disallowed redirect from https to http")
    return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_remote(url: str, timeout: float) -> bytes:
  scheme = urllib.parse.urlsplit(url).scheme.lower()
  if scheme not in _ALLOWED_SCHEMES:
    raise ValueError(f"unsupported catalog URL scheme {scheme!r}")
  opener = urllib.request.build_opener(_SameFamilyRedirectHandler)
  with opener.open(url, timeout=timeout) as resp:  # noqa: S310
    raw = resp.read(_MAX_CATALOG_BYTES + 1)
  if len(raw) > _MAX_CATALOG_BYTES:
    raise ValueError(f"catalog exceeds maximum size of {_MAX_CATALOG_BYTES} B")
  return raw


def load(
    path: str | pathlib.Path | None = None,
    *,
    url: str | None = None,
    cache_path: str | pathlib.Path | None = None,
    timeout: float = 15.0,
    strict: bool = False,
) -> Catalog:
  """Loads the catalog with precedence: path > url > env vars > bundle.

  When `url` (or `$LITERT_CATALOG_URL`) is given, fetches and validates it,
  optionally writing `cache_path` (best-effort). On network or validation error,
  raises when `strict=True`, otherwise falls back to `cache_path` (if valid) and
  finally to the bundled snapshot.
  """
  if path:
    p = pathlib.Path(path).expanduser()
    return _load_file(p, str(p))

  cache = pathlib.Path(cache_path).expanduser() if cache_path else None
  remote = url
  if not remote:
    env_path = os.environ.get(CATALOG_PATH_ENV)
    if env_path:
      p = pathlib.Path(env_path).expanduser()
      return _load_file(p, str(p))
    remote = os.environ.get(CATALOG_URL_ENV)

  if remote:
    try:
      raw = _fetch_remote(remote, timeout)
      data = json.loads(raw.decode("utf-8"))
      cat = _parse(data)
      cat.source = remote
    except (
        OSError,
        ValueError,
        urllib.error.URLError,
        http.client.HTTPException,
    ):
      if strict:
        raise
      if cache is not None and cache.is_file():
        try:
          return _load_file(cache, f"cache:{cache}")
        except (OSError, ValueError):
          pass
    else:
      if cache is not None:
        try:
          cache.parent.mkdir(parents=True, exist_ok=True)
          cache.write_bytes(raw)
        except OSError:
          pass
      return cat

  return _load_file(bundled_path(), "bundled")
