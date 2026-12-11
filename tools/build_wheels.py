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

import argparse
import datetime
import os
import subprocess
import sys

# Mapping of base package name to its pinned stable version specifier.
# Update these version numbers when preparing a new stable release.
STABLE_DEPENDENCIES = {
    "ai-edge-litert": "==2.4.1",
    "ai-edge-litert-sdk-qualcomm": "==2.4.1",
    "ai-edge-litert-sdk-mediatek": "==2.4.1",
    "litert-torch": "==0.11.1",
    "litert-quantizer": "==0.12.0",
    "litert-lm": "==0.20.1",
}

# Version specifiers that pyproject.toml keeps on a nightly dependency, as
# "<package>-nightly<specifier>". The stable build replaces the whole
# requirement with the pinned stable version; the restore puts it back.
NIGHTLY_SPECIFIERS = {
    "litert-torch": ">=0.11.0.dev20261104",
}


def configure_build(is_nightly: bool, restore: bool = False):
  pyproject_path = "pyproject.toml"
  version_path = "VERSION"

  if not os.path.exists(pyproject_path) or not os.path.exists(version_path):
    raise FileNotFoundError(
        "Could not find pyproject.toml or VERSION. Please run this script from"
        " the repository root."
    )

  # 1. Handle VERSION file
  with open(version_path, "r") as f:
    original_version = f.read().strip()

  # If original_version already has .dev, strip it to get clean base version
  base_version = original_version.split(".dev")[0]

  if restore or not is_nightly:
    # Restore or stable build uses clean base version
    with open(version_path, "w") as f:
      f.write(f"{base_version}\n")
  else:
    # Nightly build appends .devYYYYMMDD
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    nightly_version = f"{base_version}.dev{date_str}"
    with open(version_path, "w") as f:
      f.write(f"{nightly_version}\n")

  # 2. Handle pyproject.toml
  with open(pyproject_path, "r") as f:
    content = f.read()

  # Normalize project name to base 'litert-cli'
  content = content.replace(
      'name = "litert-cli-nightly"', 'name = "litert-cli"'
  )
  content = content.replace('"litert-cli-nightly[', '"litert-cli[')
  if is_nightly and not restore:
    content = content.replace(
        'name = "litert-cli"', 'name = "litert-cli-nightly"'
    )
    content = content.replace('"litert-cli[', '"litert-cli-nightly[')

  # 3. Configure dependencies
  # If restore is True, we always restore to nightly dependencies for local development
  to_nightly_deps = True if restore else is_nightly

  for pkg, stable_ver in STABLE_DEPENDENCIES.items():
    nightly_req = f"{pkg}-nightly{NIGHTLY_SPECIFIERS.get(pkg, '')}"
    if to_nightly_deps:
      content = content.replace(f'"{pkg}{stable_ver}"', f'"{nightly_req}"')
      content = content.replace(f'"{pkg}"', f'"{nightly_req}"')
    else:
      content = content.replace(f'"{nightly_req}"', f'"{pkg}{stable_ver}"')

  with open(pyproject_path, "w") as f:
    f.write(content)


def main():
  parser = argparse.ArgumentParser(
      description="Build stable or nightly wheels using uv."
  )
  parser.add_argument(
      "--type",
      choices=["stable", "nightly"],
      default="nightly",
      help="Type of wheel to build (stable or nightly).",
  )
  args = parser.parse_args()

  is_nightly = args.type == "nightly"
  print(f"Configuring setup for {args.type} build...")
  configure_build(is_nightly=is_nightly, restore=False)

  try:
    print("Running 'uv build'...")
    subprocess.run(["uv", "build"], check=True)
    print(f"Successfully built {args.type} wheels in ./dist")
  except subprocess.CalledProcessError as e:
    print(f"Error during build: {e}", file=sys.stderr)
    sys.exit(1)
  finally:
    # Always restore files back to development defaults
    print("Restoring files to development defaults...")
    configure_build(is_nightly=is_nightly, restore=True)


if __name__ == "__main__":
  main()
