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

"""Tests for the bundled model catalog and multi-file selector."""

import json
import pathlib
import urllib.error
import urllib.request

from absl.testing import absltest
from litert_cli.core import catalog


class CatalogTest(absltest.TestCase):

  def test_bundled_catalog_is_valid(self):
    raw = json.loads(catalog.bundled_path().read_text(encoding="utf-8"))
    self.assertEmpty(catalog.validate(raw))
    cat = catalog.load()
    self.assertEqual(cat.source, "bundled")
    self.assertGreaterEqual(len(cat.models), 10)
    self.assertTrue(all(m.verified for m in cat.models))

  def test_lookup_is_case_insensitive(self):
    cat = catalog.load()
    entry = cat.get("gemma-4-e2b")
    self.assertIsNotNone(entry)
    self.assertIs(cat.get("GEMMA-4-E2B"), entry)
    self.assertIs(cat.get("gemma-4-E2B-it"), entry)
    self.assertIs(cat.get("litert-community/gemma-4-E2B-it-litert-lm"), entry)
    self.assertIsNone(cat.get("missing"))

  def test_list_filters(self):
    tmp = pathlib.Path(self.create_tempdir().full_path)
    p = tmp / "models.json"
    p.write_text(
        json.dumps({
            "schema": catalog.SCHEMA,
            "updated": "2026-12-30",
            "models": [
                {
                    "id": "a",
                    "name": "A",
                    "repo": "org/a",
                    "task": "chat",
                    "variants": [
                        {"file": "a.litertlm", "targets": ["cpu", "metal"]}
                    ],
                    "verified_on": {"linux_cpu": "2026-12-30"},
                },
                {
                    "id": "b",
                    "name": "B",
                    "repo": "org/b",
                    "task": "chat",
                    "variants": [{"file": "b.litertlm", "targets": ["cpu"]}],
                },
                {
                    "id": "c",
                    "name": "C",
                    "repo": "org/c",
                    "task": "asr",
                    "variants": [{"file": "c.litertlm", "targets": ["cpu"]}],
                    "verified_on": {"linux_cpu": "2026-12-30"},
                },
            ],
        }),
        encoding="utf-8",
    )
    cat = catalog.load(p)
    self.assertEqual([m.id for m in cat.list(task="chat")], ["a", "b"])
    self.assertEqual(
        [m.id for m in cat.list(task="chat", verified_only=True)], ["a"]
    )
    self.assertEqual([m.id for m in cat.list(target="metal")], ["a"])

  def test_pick_variant_priority_target_ram_and_quant(self):
    cat = catalog.load()
    parakeet = cat.get("parakeet-tdt-0.6b")
    self.assertIsNotNone(parakeet)
    self.assertIsNone(cat.pick_variant(parakeet, targets=("metal",)))
    self.assertTrue(
        cat.pick_variant(parakeet, targets=("cpu",)).file.endswith(
            "_stateful.litertlm"
        )
    )
    qwen4 = cat.get("qwen4-35b-a3b")
    self.assertIsNotNone(qwen4)
    self.assertEqual(
        cat.pick_variant(qwen4, ram_gb=64).file, "qwen4-35b-a3b.litertlm"
    )
    self.assertEqual(
        cat.pick_variant(qwen4, ram_gb=32).file, "qwen4-35b-a3b-q2.litertlm"
    )
    self.assertEqual(
        cat.pick_variant(qwen4, ram_gb=16).file, "qwen4-35b-a3b-q2.litertlm"
    )
    self.assertEqual(
        cat.pick_variant(qwen4, quant="q2").file, "qwen4-35b-a3b-q2.litertlm"
    )
    self.assertIsNone(cat.pick_variant(qwen4, quant="fp32"))

  def test_select_file_catalog_and_heuristic(self):
    cat = catalog.load()
    sel = cat.select_file(
        "litert-community/gemma-4-E4B-it-litert-lm",
        ["gemma-4-E4B-it-gpu.litertlm", "gemma-4-E4B-it.litertlm"],
    )
    self.assertEqual(sel.source, "catalog")
    self.assertEqual(sel.file, "gemma-4-E4B-it.litertlm")

    # Does not bypass target constraints into heuristic when curated file exists.
    sel = cat.select_file(
        "parakeet-tdt-0.6b",
        ["parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm"],
        targets=("metal",),
    )
    self.assertEqual(sel.source, "ambiguous")
    self.assertIsNone(sel.file)
    # Candidates only include curated files actually present in `files`.
    self.assertEqual(
        sel.candidates, ("parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm",)
    )
    sel_subset = cat.select_file(
        "qwen4-35b-a3b", ["qwen4-35b-a3b-q2.litertlm"], quant="fp32"
    )
    self.assertEqual(sel_subset.candidates, ("qwen4-35b-a3b-q2.litertlm",))

    sel = cat.select_file(
        "org/multi",
        [
            "m_f32.litertlm",
            "m_int4.litertlm",
            "m_int8.litertlm",
            "m_int8_gpu.litertlm",
            "experimental/m_int8.litertlm",
        ],
    )
    self.assertEqual(sel.source, "heuristic")
    self.assertEqual(sel.file, "m_int8.litertlm")

    gb = 1024**3
    sel = cat.select_file(
        "org/ram",
        ["m_int8.litertlm", "m_int4.litertlm"],
        sizes={"m_int8.litertlm": 10 * gb, "m_int4.litertlm": 4 * gb},
        ram_gb=12,
    )
    self.assertEqual(sel.file, "m_int4.litertlm")

    sel = cat.select_file(
        "org/chips",
        ["m_Qualcomm_SM8650.litertlm", "m_MediaTek_MT6993.litertlm"],
    )
    self.assertEqual(sel.source, "ambiguous")
    self.assertIsNone(sel.file)
    self.assertLen(sel.candidates, 2)

  def test_validate_rejects_bad_entries(self):
    self.assertNotEmpty(catalog.validate([]))
    self.assertNotEmpty(catalog.validate({"schema": "wrong", "models": []}))
    for field in ("size_gb", "min_ram_gb"):
      for bad_val in (float("inf"), float("-inf"), float("nan")):
        with self.subTest(field=field, bad_val=bad_val):
          errs = catalog.validate({
              "schema": catalog.SCHEMA,
              "models": [{
                  "id": "m",
                  "name": "M",
                  "repo": "org/m",
                  "task": "chat",
                  "variants": [{"file": "m.litertlm", field: bad_val}],
              }],
          })
          self.assertTrue(any("finite" in e for e in errs), errs)
    bad = {
        "schema": catalog.SCHEMA,
        "updated": "bad",
        "models": [
            {
                "id": "dup",
                "name": "D1",
                "repo": "org/d1",
                "task": "nope",
                "capabilities": None,
                "summary": 1,
                "variants": [
                    {"file": "../x.litertlm", "quant": None, "runner": ""}
                ],
                "verified_on": {"linux": "bad"},
            },
            {
                "id": "dup",
                "name": "D2",
                "repo": "org/d2",
                "task": "chat",
                "variants": [{"file": "/abs.litertlm"}],
            },
        ],
    }
    errs = catalog.validate(bad)
    for needle in (
        "updated",
        "invalid task",
        "duplicate lookup key 'dup'",
        "capabilities",
        "summary",
        "unsafe file path '../x.litertlm'",
        "unsafe file path '/abs.litertlm'",
        "quant",
        "runner",
        "verified_on",
    ):
      self.assertTrue(any(needle in e for e in errs), f"missing {needle!r}")

  def test_load_remote_cache_and_redirect_safety(self):
    tmp = pathlib.Path(self.create_tempdir().full_path)
    remote = tmp / "remote.json"
    remote.write_text(
        json.dumps({
            "schema": catalog.SCHEMA,
            "updated": "2026-12-30",
            "models": [{
                "id": "r",
                "name": "R",
                "repo": "org/r",
                "task": "chat",
                "variants": [{"file": "r.litertlm"}],
            }],
        }),
        encoding="utf-8",
    )
    cache = tmp / "cache" / "models.json"
    cat = catalog.load(url=remote.as_uri(), cache_path=cache)
    self.assertIsNotNone(cat.get("r"))
    self.assertTrue(cache.is_file())

    # Broken remote falls back to cache.
    cached = catalog.load(url=(tmp / "missing.json").as_uri(), cache_path=cache)
    self.assertIsNotNone(cached.get("r"))
    self.assertStartsWith(cached.source, "cache:")

    # Unwritable cache still returns valid remote catalog.
    blocker = tmp / "blocker"
    blocker.write_text("x", encoding="utf-8")
    cat2 = catalog.load(url=remote.as_uri(), cache_path=blocker / "models.json")
    self.assertIsNotNone(cat2.get("r"))

    # Strict mode raises instead of falling back.
    with self.assertRaises(OSError):
      catalog.load(url=(tmp / "missing.json").as_uri(), strict=True)

    # Unsupported scheme falls back to bundled.
    self.assertEqual(
        catalog.load(url="ftp://example.invalid/m.json").source, "bundled"
    )

    # Redirect handler rejects https -> http downgrade and file:// redirects.
    handler = catalog._SameFamilyRedirectHandler()  # pylint: disable=protected-access
    req = urllib.request.Request("https://example.invalid/models.json")
    with self.assertRaises(urllib.error.URLError):
      handler.redirect_request(
          req, None, 302, "Found", {}, "http://example.invalid/models.json"
      )
    with self.assertRaises(urllib.error.URLError):
      handler.redirect_request(
          req, None, 302, "Found", {}, "file:///etc/passwd"
      )

  def test_bundled_omni_entries_match_omni_runner(self):
    from litert_cli.runners import omni  # pylint: disable=g-import-not-at-top

    omni_by_repo = {
        m.repo.lower(): m.file for m in omni._MODELS  # pylint: disable=protected-access
    }
    cat = catalog.load()
    omni_entries = [
        e for e in cat.models if any(v.runner == "omni" for v in e.variants)
    ]
    self.assertLen(omni_entries, 6)
    for entry in omni_entries:
      with self.subTest(entry.id):
        self.assertIn(entry.repo.lower(), omni_by_repo)
        self.assertEqual(
            entry.variants[0].file, omni_by_repo[entry.repo.lower()]
        )


if __name__ == "__main__":
  absltest.main()
