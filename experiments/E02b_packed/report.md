> **Q0 (verbatim, CLAUDE.md):** at zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

# Gate: G1 packed inference and latency (spec v2.4.1 §R3-A, §R2)

**Verdict: correctness PASS; latency cap FAIL at zero forks (vision ~8.1x, audio ~3.7x of the contemporaneous frozen p95; cap 1.3x).** This is a permanent result and is not changed by any later optimisation (see `experiments/G1b_optimization/`). The original G1 hard stop was lifted by the research lead on 2026-12-19 (protocol v2.5).

## 1. What ran
| run_id | what | status | device | GPU-h |
|---|---|---|---|---:|
| E02b_packed_20261215-2036_correctness_full | F0-F10 + R2 reader-specific tests on the packed pass, full grid | all pass | cpu | 0 |
| E02b_packed_20261215-2206_bench_g1_smoke | smoke timing; **silently ran on CPU** after a CUDA generator-device bug | superseded | cpu | 0 |
| E02b_packed_20261217-1530_bench_g1 | full campaign, 500 timed iterations, 50 warmup, batch 1, seed 0, commit 6adbad9 | ok | cuda:0 (physical GPU 6, shared machine) | 0.33 |
Spec: `experiments/E02b_packed/spec.md`. Code: `src/cow/packed.py` (deployable), `src/cow/packed_ref.py` (test-only oracle), `experiments/E02b_packed/bench_g1.py`.

## 2. Correctness
The packed pass equals the reference versioned pass within the existing tolerances on F0-F10 and on the R2 reader-specific tests (different readers choosing different producers at one position; forced-base and forced-latest equivalence; missing histories). R2 tests were mutation-checked. Review: approved after two rounds. Raw: `results/correctness.json` (tracked copy). (The packed path was validated against the reference in fp64 fixtures; deployment-precision determinism of old-logit retention is validated separately in E03c.)

## 3. Latency (p95 ms; ratio to the SAME block's frozen p95; cap 1.3x)
Vision (ViT-B/16, n=196): frozen 8.8-9.3 ms.
| F | packed F=0 | random-F | clustered-F |
|---:|---:|---:|---:|
| 0 | 74.9 (8.08x) | - | - |
| 4 | 72.5 (8.05x) | 74.6 (8.28x) | 74.5 (8.27x) |
| 8 | 74.2 (8.14x) | 76.7 (8.43x) | 76.5 (8.40x) |
| 16 | 72.4 (8.20x) | 74.6 (8.45x) | 75.2 (8.51x) |
Audio (BEATs, n=496): frozen 28.8-32.4 ms.
| F | packed F=0 | random-F | clustered-F |
|---:|---:|---:|---:|
| 0 | 110.1 (3.73x) | - | - |
| 4 | 112.3 (3.47x) | 111.8 (3.45x) | 110.9 (3.43x) |
| 8 | 107.8 (3.68x) | 110.7 (3.78x) | 110.2 (3.76x) |
| 16 | 108.1 (3.76x) | 109.6 (3.81x) | 111.0 (3.85x) |
| 32 (mechanism only) | 110.0 (3.74x) | 111.2 (3.78x) | 111.7 (3.79x) |
Full table: `results/g1_20261217-1530/latency.csv` (tracked copy). p50 values are in the same file.

## 4. Fixed-cost profile at F=0 (component timers, ms)
| Component | Vision | Audio |
|---|---:|---:|
| Transformer layers | 56.0 | 89.7 |
| Policy stand-in | 3.0 | 2.9 |
| Pack metadata | 1.8 | 1.8 |
| Heads | 1.5 | 1.5 |
| Front end | 0.2 | 2.6 |
| State init | 0.3 | 0.3 |
| Final norm | 0.04 | 0.01 |
| Total | 62.8 | 98.7 |
Layers are ~89% (vision) / ~91% (audio) of the packed time. Forks add little (0 -> 16 forks: +0.4 ratio points vision, +0.1 audio). Component level only; kernel-level profiling is in G1b.

## 5. Contention
Device identity and a GPU snapshot before/after are in `bench_g1.json` (`gpu_snapshot_before/after`): GPU 6 was idle before the run (0% util, 2 MiB) and other processes were active on other GPUs throughout; GPU 6 showed 31% util / 502 MiB after. Frozen and packed arms were interleaved in the same block, so common-mode slowdowns cancel in the ratio. No contention-adjusted figure was computed; an 8x gap is far outside plausible contention.

## 6. Not measured here (and not claimed)
- F8 memory and resident parameter bytes were NOT measured in this run. An earlier worker note of "merged per-version weights ~4.4-4.8x frozen parameters" is unverified; G1b measures resident/trainable/peak memory.
- The policy is a stand-in (3-layer scorer, 49,601 params, ~3 ms). The trained policy does not exist; it cannot change the verdict.
- No accuracy claim. The one-epoch phase-2 time/target-generation projection required by the spec is done in G2 (this run does not time training).

## 7. Deviations
- The first smoke used the CPU silently (CUDA generator device bug in `register_init`); fixed in commit 6adbad9 and the bench scripts now fail loudly. Only the 1530 campaign is authoritative.
- Shared GPU: numbers are not from an isolated device.

## 8. Compute
Campaign 0.33 GPU-h (1191.5 s). Cumulative G1/G2 budget used: ~0.4 GPU-h of 40. E03 (58.9 GPU-h ledger) is accounted separately.

## 9. Decision
The research lead lifted the hard stop (protocol v2.5): bounded G1 optimisation (G1b, <=5 GPU-h, 48 h engineering) and G2 proceed. The original 1.3x cap is unchanged and this FAIL is preserved.
