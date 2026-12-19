"""G1b entrypoint: run the bounded latency-optimisation pipeline.

  uv run python experiments/G1b_optimization/run.py --smoke
      <2 min CPU smoke of every component (no GPU; tiny data/iterations).

  uv run python experiments/G1b_optimization/run.py --full
      runs profile -> shared projections/memory -> ablation ->
      main latency campaign (P=5) -> batch-32 secondary.
      All GPU steps require physical GPU 6 exclusive (waits/retries).

Individual steps can also be run directly with their own flags (e.g. a P
sweep with bench_g1b.py --P-list 1,2,3,5).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--steps", default="profile,shared,ablate,bench,batch")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    scripts = {
        "profile": "profile_kernels.py",
        "shared": "bench_shared.py",
        "ablate": "ablate.py",
        "bench": "bench_g1b.py",
        "batch": "bench_batch.py",
    }
    extra = ["--smoke"] if args.smoke else ([] if args.full else ["--smoke"])
    for step in steps:
        if step not in scripts:
            raise SystemExit(f"unknown step {step}")
        cmd = [sys.executable, os.path.join(here, scripts[step])] + extra
        print(f"[run.py] {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"step {step} failed with rc={rc}")
    print("[run.py] done")


if __name__ == "__main__":
    main()
