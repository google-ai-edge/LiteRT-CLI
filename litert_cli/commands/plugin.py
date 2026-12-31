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

"""Commands to install, list, and uninstall LiteRT CLI plugins (v0.1)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import hashlib
import http.client
import importlib
import importlib.metadata
import json
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import click
from litert_cli import runners
from litert_cli.core import extensions
from litert_cli.core import report

PLUGIN_SCHEMA_VERSION = "0.1"
_LIST_SCHEMA = "litert.plugin.list.v0.1"
_TIMEOUT_S = 30.0
_MAX_INDEX_BYTES = 4 * 1024 * 1024
_MAX_WHEEL_BYTES = 2 * 1024 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DIST_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_PROTECTED_PACKAGES = frozenset(("litert-cli", "litert-cli-nightly"))
_ENTRY_POINT_GROUPS = (
    ("runner", runners.ENTRY_POINT_GROUP),
    ("command", extensions.ENTRY_POINT_GROUP),
)

_PLATFORM_ALIASES = {
    "darwin": "macos",
    "macos": "macos",
    "osx": "macos",
    "linux": "linux",
    "win32": "windows",
    "windows": "windows",
}
_ARCH_ALIASES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "arm64": "arm64",
    "aarch64": "arm64",
}


@dataclasses.dataclass(frozen=True)
class InstalledPlugin:
  """One installed third-party runner or CLI command plugin."""

  name: str
  kind: str  # "runner" or "command"
  package: str
  version: str
  entry_point: str
  status: str  # "ok" or error description

  def to_dict(self) -> dict[str, str]:
    return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class _InstallPlan:
  """Resolved plugin package details shown to the user before installing."""

  label: str
  target: str  # HTTPS URL, absolute local path, or PyPI requirement spec
  is_remote: bool
  sha256: str | None = None


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Rejects redirects to any scheme other than `https://`."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    parsed = urllib.parse.urlsplit(newurl)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
      raise urllib.error.URLError(
          f"disallowed redirect to non-HTTPS URL {newurl!r}"
      )
    return super().redirect_request(req, fp, code, msg, headers, newurl)


def _host_platform() -> tuple[str, str]:
  plat = _PLATFORM_ALIASES.get(sys.platform.lower(), sys.platform.lower())
  arch = _ARCH_ALIASES.get(
      platform.machine().lower(), platform.machine().lower()
  )
  return plat, arch


def _normalize_dist_name(name: str) -> str:
  """Normalizes a Python distribution name per PEP 503."""
  return re.sub(r"[-_.]+", "-", name).lower()


def _is_url(source: str) -> bool:
  parsed = urllib.parse.urlsplit(source)
  return bool(parsed.scheme) and (
      parsed.scheme.lower() in ("http", "https", "ftp", "file")
      or "://" in source
  )


def _reject_control_chars(value: str, field: str) -> str:
  """Rejects ASCII/C1 control characters that could spoof terminal output."""
  if _CONTROL_CHAR_RE.search(value):
    raise click.ClickException(
        f"Invalid {field}: control characters are not allowed."
    )
  return value


def _validate_https_url(url: str) -> str:
  _reject_control_chars(url, "plugin URL")
  parsed = urllib.parse.urlsplit(url)
  if parsed.scheme.lower() != "https" or not parsed.netloc:
    raise click.ClickException(
        f"Unsupported plugin URL {url!r}: only https:// URLs are allowed."
    )
  return url


def _validate_sha256_format(expected: str, label: str = "plugin") -> str:
  if not _SHA256_RE.fullmatch(expected):
    raise click.ClickException(
        f"Invalid SHA-256 checksum for {label}: expected 64 hex characters."
    )
  return expected.lower()


def _verify_sha256(path: pathlib.Path, expected: str, label: str) -> None:
  expected_norm = _validate_sha256_format(expected, label)
  digest = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(_CHUNK_BYTES):
      digest.update(chunk)
  actual = digest.hexdigest().lower()
  if actual != expected_norm:
    raise click.ClickException(
        f"SHA-256 mismatch for {label}: expected {expected_norm}, got {actual}."
    )


def _download(url: str, dest: pathlib.Path, *, max_bytes: int) -> pathlib.Path:
  """Downloads an HTTPS `url` to `dest`, enforcing HTTPS-only redirects."""
  url = _validate_https_url(url)
  req = urllib.request.Request(url, headers={"User-Agent": "litert-cli"})
  opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)
  total = 0
  try:
    with opener.open(req, timeout=_TIMEOUT_S) as resp:  # noqa: S310
      with dest.open("wb") as out:
        while chunk := resp.read(_CHUNK_BYTES):
          total += len(chunk)
          if total > max_bytes:
            raise click.ClickException(
                f"Download from {url} exceeded the {max_bytes} byte limit."
            )
          out.write(chunk)
  except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
    raise click.ClickException(f"Could not download {url}: {e}") from e
  return dest


def _resolve_package_url(index_source: str, pkg_url: str) -> str:
  """Resolves a manifest package URL relative to a remote or local index."""
  _reject_control_chars(pkg_url, "package URL")
  if _is_url(pkg_url):
    return _validate_https_url(pkg_url)
  if _is_url(index_source):
    base = _validate_https_url(index_source)
    return _validate_https_url(urllib.parse.urljoin(base, pkg_url))
  local_dir = pathlib.Path(index_source).expanduser().parent
  return _reject_control_chars(
      str((local_dir / pkg_url).resolve()), "package path"
  )


def _select_package(
    index_data: Mapping[str, Any],
    *,
    plugin_id: str | None,
    host_plat: str,
    host_arch: str,
) -> tuple[str, str, Mapping[str, Any]]:
  """Selects `(plugin_id, version, package)` from a v0.1 plugin index."""
  if str(index_data.get("schema")) != PLUGIN_SCHEMA_VERSION:
    raise click.ClickException(
        f"Unsupported plugin index schema: {index_data.get('schema')!r}"
        f" (expected {PLUGIN_SCHEMA_VERSION!r})."
    )
  raw_plugins = index_data.get("plugins")
  plugins = (
      [e for e in raw_plugins if isinstance(e, Mapping)]
      if isinstance(raw_plugins, list)
      else []
  )
  if not plugins:
    raise click.ClickException("Plugin index has no plugins.")

  available = ", ".join(repr(str(e.get("id"))) for e in plugins)
  if plugin_id:
    chosen = next((e for e in plugins if e.get("id") == plugin_id), None)
    if chosen is None:
      raise click.ClickException(
          f"Plugin {plugin_id!r} not found in index. Available: {available}."
      )
  elif len(plugins) == 1:
    chosen = plugins[0]
  else:
    raise click.ClickException(
        "Index contains multiple plugins; choose one with --plugin ID."
        f" Available: {available}."
    )

  cid = _reject_control_chars(str(chosen.get("id") or "unknown"), "plugin id")
  version = _reject_control_chars(
      str(chosen.get("version") or "0.1.0"), "plugin version"
  )
  packages = chosen.get("packages")
  if not isinstance(packages, list) or not packages:
    raise click.ClickException(f"Plugin '{cid}' has no packages in index.")

  def score(pkg: Mapping[str, Any]) -> int | None:
    p_plat = str(pkg.get("platform") or "any").lower()
    p_plat = _PLATFORM_ALIASES.get(p_plat, p_plat)
    p_arch = str(pkg.get("arch") or "any").lower()
    p_arch = _ARCH_ALIASES.get(p_arch, p_arch)
    if p_plat not in ("any", host_plat) or p_arch not in ("any", host_arch):
      return None
    return (2 if p_plat == host_plat else 0) + (1 if p_arch == host_arch else 0)

  best_score = -1
  best_pkg: Mapping[str, Any] | None = None
  for pkg in packages:
    if not isinstance(pkg, Mapping) or not isinstance(pkg.get("url"), str):
      continue
    s = score(pkg)
    if s is not None and s > best_score:
      best_score = s
      best_pkg = pkg

  if best_pkg is None:
    raise click.ClickException(
        f"No package for '{cid}' matches this platform"
        f" ({host_plat}/{host_arch})."
    )
  return cid, version, best_pkg


def _pip_command(action: str, args: Sequence[str]) -> tuple[list[str], str]:
  """Returns `(argv, printable_cmd)` using `uv` if available, else `pip`."""
  uv_path = shutil.which("uv")
  if uv_path:
    cmd = [uv_path, "pip", action]
    if sys.executable:
      cmd += ["--python", sys.executable]
    cmd.extend(args)
    return cmd, f"uv pip {action}"
  return (
      [sys.executable or "python3", "-m", "pip", action, *args],
      f"pip {action}",
  )


def _iter_entry_points() -> Iterator[tuple[str, importlib.metadata.EntryPoint]]:
  """Yields `(kind, entry_point)` for installed plugins without loading them."""
  for kind, group in _ENTRY_POINT_GROUPS:
    points = sorted(
        importlib.metadata.entry_points(group=group),
        key=lambda p: (p.name, p.value),
    )
    for point in points:
      yield kind, point


def _check_runner(point: importlib.metadata.EntryPoint) -> str:
  """Returns 'ok' if a runner entry point loads cleanly, else an error."""
  try:
    inst = point.load()()
    if not isinstance(inst, runners.Runner):
      return "not a subclass of litert_cli.runners.Runner"
    if inst.api_version != runners.API_VERSION:
      return (
          f"api_version={inst.api_version} (expected {runners.API_VERSION})"
      )
    return "ok"
  except Exception as e:  # pylint: disable=broad-exception-caught
    return f"{type(e).__name__}: {e}"


def discover_installed() -> list[InstalledPlugin]:
  """Returns all installed third-party runner and command plugins."""
  found: list[InstalledPlugin] = []
  for kind, point in _iter_entry_points():
    pkg = point.dist.name if point.dist else "unknown"
    ver = point.dist.version if point.dist else "unknown"
    status = (
        _check_runner(point)
        if kind == "runner"
        else (extensions.check(point) or "ok")
    )
    found.append(
        InstalledPlugin(
            name=point.name,
            kind=kind,
            package=pkg,
            version=ver,
            entry_point=point.value,
            status=status,
        )
    )
  return found


def _resolve_package_for_uninstall(name: str) -> str:
  """Maps a registered plugin name to its distribution name without loading."""
  for _, point in _iter_entry_points():
    if point.name == name and point.dist and point.dist.name:
      return point.dist.name
  return name


def _is_index_source(source: str) -> bool:
  if _is_url(source):
    return urllib.parse.urlsplit(source).path.lower().endswith(".json")
  p = pathlib.Path(source).expanduser()
  return p.suffix.lower() == ".json" and p.is_file()


def _wheel_filename(url: str) -> str:
  name = pathlib.PurePosixPath(urllib.parse.urlsplit(url).path).name
  if not name or "/" in name or "\\" in name or name in (".", ".."):
    raise click.ClickException(f"Cannot determine filename from URL {url!r}.")
  return name


def _plan_install(
    source: str,
    tmpdir: pathlib.Path,
    *,
    plugin_id: str | None,
    sha256: str | None,
) -> _InstallPlan:
  """Resolves `source` into an `_InstallPlan` before asking user consent."""
  source = _reject_control_chars(source.strip(), "plugin source")
  if not source:
    raise click.UsageError("Plugin source must not be empty.")
  if sha256 is not None:
    sha256 = _validate_sha256_format(sha256, source)

  if _is_index_source(source):
    if _is_url(source):
      index_path = _download(
          source, tmpdir / "index.json", max_bytes=_MAX_INDEX_BYTES
      )
    else:
      index_path = pathlib.Path(source).expanduser()
    try:
      index_data = json.loads(index_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
      raise click.ClickException(
          f"Invalid JSON in plugin index {source}: {e}"
      ) from e
    if not isinstance(index_data, Mapping):
      raise click.ClickException(
          f"Plugin index {source} must be a JSON object."
      )
    host_plat, host_arch = _host_platform()
    cid, version, pkg = _select_package(
        index_data,
        plugin_id=plugin_id,
        host_plat=host_plat,
        host_arch=host_arch,
    )
    resolved = _resolve_package_url(source, pkg["url"])
    expected_sha = sha256 or (
        _validate_sha256_format(str(pkg["sha256"]), f"{cid} {version}")
        if pkg.get("sha256")
        else None
    )
    is_remote = _is_url(resolved)
    if not is_remote and expected_sha and not pathlib.Path(resolved).is_file():
      raise click.ClickException(
          f"SHA-256 verification requires an existing file, not {resolved!r}."
      )
    return _InstallPlan(
        label=f"{cid} {version}",
        target=resolved,
        is_remote=is_remote,
        sha256=expected_sha,
    )

  if _is_url(source):
    url = _validate_https_url(source)
    return _InstallPlan(
        label=_wheel_filename(url), target=url, is_remote=True, sha256=sha256
    )

  local = pathlib.Path(source).expanduser()
  if local.exists():
    if sha256 and not local.is_file():
      raise click.ClickException(
          f"--sha256 requires a local file or HTTPS wheel URL, not {source!r}."
      )
    return _InstallPlan(
        label=local.name,
        target=str(local.resolve()),
        is_remote=False,
        sha256=sha256,
    )

  if source.startswith("-"):
    raise click.ClickException(
        f"Invalid plugin source {source!r}: package spec must not start"
        " with '-'."
    )
  if "@" in source or "://" in source:
    raise click.ClickException(
        f"Unsupported direct-URL requirement {source!r}: pass an https://"
        " wheel URL or a plain package name instead."
    )
  if sha256:
    raise click.ClickException(
        f"--sha256 requires a local file or HTTPS wheel URL, not {source!r}."
    )
  return _InstallPlan(label=source, target=source, is_remote=False)


def _confirm_install(plan: _InstallPlan, *, yes: bool) -> None:
  """Warns about code execution from untrusted plugins and asks confirmation."""
  label = _reject_control_chars(plan.label, "plugin label")
  target = _reject_control_chars(plan.target, "plugin source")
  click.secho(
      "Warning: Plugins execute Python code in your environment with your"
      " permissions. Only install plugins from sources you trust.",
      fg="yellow",
      err=True,
  )
  click.echo(f"  Plugin : {label}", err=True)
  click.echo(f"  Source : {target}", err=True)
  click.echo(
      f"  SHA-256: {plan.sha256 or 'not provided (unverified)'}", err=True
  )
  if not yes and not click.confirm(
      "Do you trust this source and want to install?", default=False, err=True
  ):
    raise click.Abort()


def _fetch_install_target(plan: _InstallPlan, tmpdir: pathlib.Path) -> str:
  """Downloads remote wheels and verifies SHA-256 if provided."""
  if plan.is_remote:
    dest = tmpdir / _wheel_filename(plan.target)
    click.echo(f"Downloading {plan.label} from {plan.target}", err=True)
    _download(plan.target, dest, max_bytes=_MAX_WHEEL_BYTES)
    if plan.sha256:
      _verify_sha256(dest, plan.sha256, plan.label)
    return str(dest)

  if plan.sha256:
    _verify_sha256(pathlib.Path(plan.target), plan.sha256, plan.label)
  return plan.target


def _require_text_mode(subcommand: str) -> None:
  if report.is_json_mode():
    raise click.UsageError(
        f"'plugin {subcommand}' does not support --json yet. Run it without"
        " --json (or unset LITERT_JSON) to get its text output."
    )


@report.supports_json
@click.group(
    "plugin",
    help=(
        "Install, list, and manage LiteRT CLI plugins (v0.1, experimental)."
    ),
)
def plugin_cmd() -> None:
  """Install, list, and manage LiteRT CLI plugins (v0.1, experimental)."""


@plugin_cmd.command("list")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON.")
def list_cmd(as_json: bool) -> None:
  """Lists installed runner and command plugins."""
  installed = discover_installed()
  builtin_runners = sorted(runners._BUILTIN)  # pylint: disable=protected-access
  reporter = report.get()
  if as_json or reporter.json_mode:
    reporter.json_mode = True
    reporter.emit(
        _LIST_SCHEMA,
        {
            "plugins": [p.to_dict() for p in installed],
            "builtin_runners": builtin_runners,
        },
    )
    return
  if not installed:
    reporter.echo("No third-party plugins installed.")
  else:
    reporter.echo(f"{len(installed)} installed plugin(s):")
    for p in installed:
      suffix = "" if p.status == "ok" else f" [ERROR: {p.status}]"
      reporter.echo(
          f"  - {p.name} ({p.kind}) from {p.package}=={p.version}{suffix}"
      )
  reporter.echo(f"Built-in runners: {', '.join(builtin_runners)}")


@plugin_cmd.command("install")
@click.argument("source")
@click.option(
    "--plugin",
    "plugin_id",
    default=None,
    help="Plugin id to install when SOURCE is a multi-plugin index.json.",
)
@click.option(
    "--sha256",
    default=None,
    help="Expected SHA-256 hex digest of the downloaded wheel.",
)
@click.option(
    "-U",
    "--upgrade",
    is_flag=True,
    help="Upgrade the plugin package if already installed.",
)
@click.option(
    "--no-deps",
    is_flag=True,
    help="Do not install package dependencies.",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Skip the trust confirmation prompt.",
)
def install_cmd(
    source: str,
    plugin_id: str | None,
    sha256: str | None,
    upgrade: bool,
    no_deps: bool,
    yes: bool,
) -> None:
  """Installs a plugin from an HTTPS URL (wheel or index.json), path, or PyPI.

  Examples:

    $ litert plugin install https://example.com/plugins/my-runner/index.json

    $ litert plugin install https://example.com/plugins/my_runner-0.1.0.whl

    $ litert plugin install ./examples/runner_plugin
  """
  _require_text_mode("install")
  before = {(kind, point.name) for kind, point in _iter_entry_points()}
  with tempfile.TemporaryDirectory(prefix="litert_plugin_") as tmp:
    tmpdir = pathlib.Path(tmp)
    plan = _plan_install(source, tmpdir, plugin_id=plugin_id, sha256=sha256)
    _confirm_install(plan, yes=yes)
    target = _fetch_install_target(plan, tmpdir)
    args: list[str] = []
    if upgrade:
      args.append("--upgrade")
    if no_deps:
      args.append("--no-deps")
    args.append(target)
    cmd, display = _pip_command("install", args)
    click.echo(f"Installing {plan.label} ({display})...", err=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode:
      raise click.ClickException(
          f"Failed to install plugin '{plan.label}'"
          f" (exit code {result.returncode})."
      )
  importlib.invalidate_caches()
  after = discover_installed()
  added = [p for p in after if (p.kind, p.name) not in before]
  click.echo(f"Installed plugin: {plan.label}")
  if added:
    for p in added:
      click.echo(f"  Registered {p.kind}: {p.name} ({p.package}=={p.version})")
  elif after:
    click.echo(
        "  Active plugins: "
        + ", ".join(f"{p.name} ({p.kind})" for p in after)
    )


@plugin_cmd.command("uninstall")
@click.argument("name")
def uninstall_cmd(name: str) -> None:
  """Uninstalls a plugin by package name or registered runner/command name."""
  _require_text_mode("uninstall")
  raw = name.strip()
  if not raw:
    raise click.UsageError("Plugin name must not be empty.")
  target_pkg = _resolve_package_for_uninstall(raw)
  if not _DIST_NAME_RE.fullmatch(target_pkg):
    raise click.ClickException(
        f"Invalid plugin package name {target_pkg!r}."
    )
  if _normalize_dist_name(target_pkg) in _PROTECTED_PACKAGES:
    raise click.ClickException(
        f"Refusing to uninstall core package '{target_pkg}'."
    )
  uninstall_args = [target_pkg] if shutil.which("uv") else ["-y", target_pkg]
  cmd, display = _pip_command("uninstall", uninstall_args)
  click.echo(f"Uninstalling {target_pkg} ({display})...", err=True)
  result = subprocess.run(cmd, check=False)
  if result.returncode:
    raise click.ClickException(
        f"Failed to uninstall '{target_pkg}' (exit code {result.returncode})."
    )
  importlib.invalidate_caches()
  click.echo(f"Uninstalled plugin: {target_pkg}")
