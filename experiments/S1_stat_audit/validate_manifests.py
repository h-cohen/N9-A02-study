"""Role-ID guard for E01 composition manifests (future confirmatory runs).

Checks that every row records a non-blank source ID for every role used by the
composition (audio: old, new, background; vision: donor, target/host, and the
old-absent host when applicable).  Reads manifest CSV metadata only; it never
opens audio/image files, test annotations or test content.

Exit code is non-zero when any required role ID is blank.

Usage:
    uv run python experiments/S1_stat_audit/validate_manifests.py --split dev
    uv run python experiments/S1_stat_audit/validate_manifests.py --split all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from cow.stats.manifest_guard import validate_manifest_rows  # noqa: E402

E01 = os.path.join(EXP_ROOT, "E01_compositions")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--e01-dir", default=E01)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    sp = None if args.split == "all" else args.split
    out = {}
    with open(os.path.join(args.e01_dir, "audio_families.csv"), newline="") as f:
        out["audio"] = validate_manifest_rows(list(csv.DictReader(f)), "audio",
                                              split=sp)
    with open(os.path.join(args.e01_dir, "vision_families.csv"), newline="") as f:
        out["vision"] = validate_manifest_rows(list(csv.DictReader(f)), "vision",
                                               split=sp)
    ok = all(v["ok"] for v in out.values())
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for k, v in out.items():
            print(f"{k} split={v['split']} rows={v['n_rows']} issues={v['n_issues']} "
                  f"ok={v['ok']} missing={v['missing_counts']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
