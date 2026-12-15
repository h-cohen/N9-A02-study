# E02b_packed — G1 packed five-phase inference skeleton + latency (spec v2.4.1 §R3-A, §R2 tests)

## Decision and claim
- Decision: does a packed CoW inference pass meet the latency cap (batch-1 p95 <= 1.3x a CONTEMPORANEOUS frozen reference; indicative 20.93 ms vision, 38.35 ms audio) at zero forks and with random and clustered fork masks at F = 4, 8, 16 (audio also 32, mechanism only)? If zero forks already misses the cap: profile the fixed cost and STOP (hard stop for the research lead).
- No accuracy claim. Latency claims need the packed implementation; the reference pass (36-150x frozen) is not a latency number.
- Shared GPUs: numbers are INDICATIVE; final numbers come later on an isolated device.

## Method
Build a packed five-phase skeleton (new module, e.g. `src/cow/packed.py`; do not break `versioned.py`/refs, which stay the correctness reference):
- every head, register (one per phase), preprocessing boundary, policy (fork/read selection) step, routing step and realistic gather (reader-specific read indices; producer K/V; one key per visible position per query);
- batch size 1, same device as the frozen reference; merged per-version weights vs on-the-fly LoRA both timed if cheap.
Correctness on the PACKED pass (equal to reference within the existing tolerances): F0-F10 from `experiments/E02_fixtures/spec.md` (read it; reuse `src/cow/fixtures.py`), PLUS the R2 reader-specific tests (docs/SPEC_N9-A02_v2.4.md §R2 "Retention (T1) survives"): (a) different readers choosing different producers at one position; (b) forced-base and forced-latest equivalence; (c) missing histories; (d) policy perturbation (changing a later policy output/params does not change any earlier reader's outputs, exactly). Report max abs diffs.
Timing protocol: warm-up, torch.cuda.synchronize around each pass, interleaved blocks of {frozen reference, packed@F0, packed@random F, packed@clustered F} so contention hits all arms alike, contention log (nvidia-smi util/mem from other processes before/after each block), >= 500 timed iterations per cell, report p50/p95 and the ratio of p95 to the SAME block's frozen-reference p95. Vision F in {0,4,8,16}; audio F in {0,4,8,16,32(mechanism only)}; masks: random and clustered (contiguous blobs). Memory/params reported separately.
Also (spec R3-A): time one phase-2 epoch and target generation (cost projection for G2) — only as an estimate from the packed pass, no training here.

## Criteria
- Pass bar: F0-F10 + R2 tests pass on packed; p95 <= 1.3x contemporaneous reference at F0 and at the F values; any miss is reported, not hidden.
- Stop: zero forks misses cap -> profile fixed cost (per-component timers), write report, STOP.

## Implementation contract
- Allowed: `src/cow/packed*.py`, `src/cow/fixtures.py` (append new packed fixtures only; do not weaken existing), `experiments/E02b_packed/**`, `tests/`.
- Dev/smoke data only; no test split. One idle GPU at a time for timing (leave one idle); correctness tests may use CPU.
- Report: experiments/E02b_packed/report.md (Q0, gate G1, per-fixture table, latency table with ratios, contention, deviations, GPU-h, decisions).
