> **Q0 (verbatim, CLAUDE.md):** At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

# Gate: E03c snapshot validation (v2.5 P1, C1)

**Gate name:** E03c_snapshot_validation — genuine fork-only extension preserves historical phase-1 logits (A vs D, reference + packed, fp64 fixture + fp32 deployment).

## 1. What ran

| run_id | what | status | device | duration_sec | GPU-h |
|---|---|---|---|---:|---:|
| E03c_snapshot_validation_20261219-0400_full | full grid (3 seeds x 2 modalities; headline cell n=500, all cells screened) | ok | cuda | 2866.5 | 0.796 |
| E03c_snapshot_validation_20261219-0358_smoke | smoke (CPU; final; earlier development smoke attempts failed and are superseded) | ok | cpu | 76.3 | 0 |

- Checkpoints: E03 phase-1 Variant A, seeds [0, 1, 2] (paths/hashes in `E03c_snapshot_validation_20261219-0400_full/config.json`). Dev inputs only; no test split read.
- Core set: D1(ii) fixed 500-input subset per stream per seed (`D1.d1_ii_indices(N_dev, n_ii=500, ii_seed=0)`).
- Deterministic kernels: `torch.use_deterministic_algorithms(True)`, cuDNN benchmark off/deterministic, cuDNN and matmul TF32 **off**; deployment dtype fp32; fp64 fixture in float64 with the dtype-preserving GELU override (E02 fixtures).
- Conditions: **A** plain phase-1 forward; **D** genuine fork-only P-phase extension (base v1 kept live everywhere, forks ADD later versions; phase-1 reader reads v1 only) in `cow.versioned` and `cow.packed`; **B/C/B'** D0/D1 restricted-before/after and the D1 `fork_only` read-removal map.

## 2. A vs D headline (primary cell, all 500 core inputs)

Primary cell: P=5, random forks F=16, later adapters `synthetic_later_params` at 1.0 x calibrated 10% block-output change, later reads forced-latest.

| stream | seed | n | ref max \|dlogit\| | ref mean | ref bitwise rate | packed max | packed mean | packed bitwise | ref-packed max | per-class max | dAP (ref) | dBrier (ref) | fp32 tol ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio | seed0 | 500 | 4.959e-05 | 6.351e-06 | 0.000 | 0 | 0 | 1.000 | 4.959e-05 | 4.959e-05 | 0 | -2.742e-09 | True |
| audio | seed1 | 500 | 4.292e-05 | 4.857e-06 | 0.000 | 0 | 0 | 1.000 | 4.292e-05 | 4.292e-05 | -1.251e-06 | -1.438e-08 | True |
| audio | seed2 | 500 | 3.433e-05 | 4.367e-06 | 0.000 | 0 | 0 | 1.000 | 3.433e-05 | 3.433e-05 | 0 | 1.456e-08 | True |
| vision | seed0 | 500 | 7.534e-05 | 3.587e-06 | 0.000 | 7.057e-05 | 3.465e-06 | 0.000 | 5.150e-05 | 7.534e-05 | 0 | 1.864e-09 | True |
| vision | seed1 | 500 | 6.390e-05 | 3.354e-06 | 0.000 | 1.097e-04 | 3.400e-06 | 0.000 | 6.771e-05 | 6.390e-05 | 0 | 2.065e-09 | True |
| vision | seed2 | 500 | 8.965e-05 | 4.763e-06 | 0.000 | 8.869e-05 | 4.710e-06 | 0.000 | 9.346e-05 | 8.965e-05 | 0 | 2.687e-08 | True |

- audio 3-seed worst: ref max 4.959e-05, packed max 0, ref-packed max 4.959e-05, min ref bitwise rate 0.000, min packed bitwise rate 1.000; fp64 identity is asserted in the fixture below (tolerance 1e-6).
- vision 3-seed worst: ref max 8.965e-05, packed max 1.097e-04, ref-packed max 9.346e-05, min ref bitwise rate 0.000, min packed bitwise rate 0.000; fp64 identity is asserted in the fixture below (tolerance 1e-6).

**Answer.** No genuine fork-only cell violated the tolerance. fp64 fixture: 192/192 cells pass (max ref vs A 7.905e-14, max packed vs A 0; tolerance 1e-6). fp32 deployment: across all 1452 reported cell rows the max |dlogit| is 8.965e-05 (ref), 1.097e-04 (packed), 9.346e-05 (ref vs packed), all within the measured A-path fp32 arithmetic noise tolerance (max(5e-4, 4 x A path noise)); 0 rows exceed it. Primary 500-input cells: audio packed is bitwise equal to A (rate 1.0), vision packed/reference differ only at fp32 rounding level (rates 0.0), AP/Brier changes ~1e-8..1e-6. Adding later adapters, registers, forks and later reads leaves the phase-1 output unchanged; D1 `fork_only` differs because it is a different read map (B'), not D.

## 3. Numerical precision and determinism

### fp64 fixture (short synthetic input, fresh CPU backbone, dtype-preserving GELU)

| stream_seed | n_cells | n_ok | max ref vs A | max packed vs A | max ref vs packed |
|---|---:|---:|---:|---:|---:|
| audio_s0 | 33 | 33 | 6.395e-14 | 0 | 6.395e-14 |
| audio_s1 | 33 | 33 | 7.905e-14 | 0 | 7.905e-14 |
| audio_s2 | 33 | 33 | 5.684e-14 | 0 | 5.684e-14 |
| vision_s0 | 31 | 31 | 3.197e-14 | 0 | 3.197e-14 |
| vision_s1 | 31 | 31 | 3.553e-14 | 0 | 3.553e-14 |
| vision_s2 | 31 | 31 | 3.730e-14 | 0 | 3.730e-14 |

### fp32 deployment noise floor and repeat determinism

| stream_seed | A repeat bitwise | A repeat max | A single vs batched | A vs common dense P1 | fp32 tolerance used | D repeats bitwise |
|---|---|---:|---:|---:|---:|---|
| audio_seed0 | True | 0 | 9.918e-05 | 1.068e-04 | 5.000e-04 | True |
| audio_seed1 | True | 0 | 6.294e-05 | 7.057e-05 | 5.000e-04 | True |
| audio_seed2 | True | 0 | 5.722e-05 | 7.248e-05 | 5.000e-04 | True |
| vision_seed0 | True | 0 | 5.341e-05 | 2.575e-05 | 5.000e-04 | True |
| vision_seed1 | True | 0 | 1.383e-04 | 4.292e-05 | 5.531e-04 | True |
| vision_seed2 | True | 0 | 1.545e-04 | 3.624e-05 | 6.180e-04 | True |

Deployment precision is fp32 (E03 diagnostics/inference path; no bf16/fp16 claim). Determinism: A run twice bitwise equal; D versioned and packed run twice bitwise equal on the audit input.

## 4. Conditions B/C/B' (D0/D1 maps; all 500 core inputs, O-fit claims)

| stream_seed | claim_frac | fixed-map after==before bitwise | B restricted_before max / mean | C restricted_after (syn) max | C restricted_after (tr) max | B' D1 fork_only (syn) max | B' D1 fork_only (tr) max |
|---|---:|---|---:|---:|---:|---:|---:|
| audio_seed0 | 0.716 | {'synthetic': True, 'trained': True} | 61.3597 / 8.3744 | 61.3597 | 61.3597 | 59.8931 | 57.6354 |
| audio_seed1 | 0.716 | {'synthetic': True, 'trained': True} | 57.6925 / 7.1743 | 57.6925 | 57.6925 | 47.6902 | 48.5872 |
| audio_seed2 | 0.716 | {'synthetic': True, 'trained': True} | 46.8053 / 6.8861 | 46.8053 | 46.8053 | 50.3054 | 50.6581 |
| vision_seed0 | 0.516 | {'synthetic': True, 'trained': True} | 20.9593 / 1.7975 | 20.9593 | 20.9593 | 22.0193 | 21.5583 |
| vision_seed1 | 0.516 | {'synthetic': True, 'trained': True} | 19.5912 / 1.7319 | 19.5912 | 19.5912 | 24.7150 | 25.2323 |
| vision_seed2 | 0.516 | {'synthetic': True, 'trained': True} | 26.4995 / 2.3419 | 26.4995 | 26.4995 | 33.7242 | 33.6669 |

## 5. Audit: what D1 `fork_only` actually computes

D1 fork_only makes version-1 queries read ONLY version-2 (claimed/forked) patch states plus their own register: base patch keys are removed, so old readers lose their own keys and base states are recomputed under that read map. It is a read-removal map (B'), not a genuine fork-only extension.

- Code: `src/cow/diag/common.py::attention_mask_for_mode` (`mode='fork_only'`); `fork_keys = (key_ver == 2) | is_reg`; a version-1 (old) query reads only those keys. Audit: old query reads base v1 = False, reads fork v2 = True, reads own register = True, visible patch keys at 2 of 2 claimed positions (base keys lost).
- Genuine fork-only D keeps base v1 live everywhere; phase-1 reader reads all base v1: True.
- Therefore B' is a different model from A (old readers lose their own keys and base states are recomputed under the restricted map); its nonzero A-vs-B' diffs are not a snapshot-retention violation, and E03b's read-map explanation is confirmed only for B', not for genuine D.

## 6. Per-cell table (grid; screened on the pre-registered 16-input core subset)

Each grid cell row below is the worst over the 3 seeds for that stream/cell (screening subset n=16; non-baseline adapter/read cells verified bitwise identical to their structural baseline on an audit input and reported with the structural subset metrics; the primary cell is separately evaluated on all 500 inputs in section 2). Full per-seed/per-input-size rows: runs/<run_id>/cells.csv.

| stream | P | forks | F | later source | rel scale | read | n | ref max | packed max | ref bitwise | packed bitwise | ref-packed | worst dAP | worst dBrier | tol ok |
|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio | 1 | zero | 0 | none | 0.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | trained | 1.0 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | trained | 1.0 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 4 | trained | 1.0 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 2.098e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | trained | 1.0 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | trained | 1.0 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 8 | trained | 1.0 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 2.053e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | trained | 1.0 | forced_base | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | trained | 1.0 | forced_latest | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 16 | trained | 1.0 | forced_random | 16 | 4.959e-05 | 0 | 0.000 | 1.000 | 4.959e-05 | 0 | 2.126e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 0.01 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 0.01 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 0.01 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 0.1 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 0.1 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 0.1 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 1.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 1.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 1.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 10.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 10.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | synthetic_later_params | 10.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | trained | 1.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | trained | 1.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | clustered | 32 | trained | 1.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 2.141e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | trained | 1.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | trained | 1.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 4 | trained | 1.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 5.956e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | trained | 1.0 | forced_base | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | trained | 1.0 | forced_latest | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 8 | trained | 1.0 | forced_random | 16 | 4.196e-05 | 0 | 0.000 | 1.000 | 4.196e-05 | 0 | 1.474e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | trained | 1.0 | forced_base | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | trained | 1.0 | forced_latest | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 16 | trained | 1.0 | forced_random | 16 | 2.861e-05 | 0 | 0.000 | 1.000 | 2.861e-05 | 0 | 2.853e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 0.01 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 0.01 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 0.1 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 0.1 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 1.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 1.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 10.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | synthetic_later_params | 10.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | trained | 1.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | trained | 1.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | random | 32 | trained | 1.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 3.839e-08 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 0.01 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 0.01 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 0.01 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 0.1 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 0.1 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 0.1 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 1.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 1.0 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 1.0 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 10.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 10.0 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | synthetic_later_params | 10.0 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | trained | 1.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | trained | 1.0 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 2 | zero | 0 | trained | 1.0 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | trained | 1.0 | forced_base | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | trained | 1.0 | forced_latest | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 4 | trained | 1.0 | forced_random | 16 | 3.290e-05 | 0 | 0.000 | 1.000 | 3.290e-05 | 0 | 4.205e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | trained | 1.0 | forced_base | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | trained | 1.0 | forced_latest | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 8 | trained | 1.0 | forced_random | 16 | 4.768e-05 | 0 | 0.000 | 1.000 | 4.768e-05 | 0 | 6.710e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | trained | 1.0 | forced_base | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | trained | 1.0 | forced_latest | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 16 | trained | 1.0 | forced_random | 16 | 3.242e-05 | 0 | 0.000 | 1.000 | 3.242e-05 | 0 | 4.310e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 0.01 | forced_base | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 0.01 | forced_random | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 0.1 | forced_base | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 0.1 | forced_random | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 1.0 | forced_base | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 1.0 | forced_random | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 10.0 | forced_base | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | synthetic_later_params | 10.0 | forced_random | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | trained | 1.0 | forced_base | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | trained | 1.0 | forced_latest | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | clustered | 32 | trained | 1.0 | forced_random | 16 | 3.815e-05 | 0 | 0.000 | 1.000 | 3.815e-05 | 0 | 4.098e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | trained | 1.0 | forced_base | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | trained | 1.0 | forced_latest | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 4 | trained | 1.0 | forced_random | 16 | 4.387e-05 | 0 | 0.000 | 1.000 | 4.387e-05 | 0 | 3.229e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | trained | 1.0 | forced_base | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | trained | 1.0 | forced_latest | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 8 | trained | 1.0 | forced_random | 16 | 3.624e-05 | 0 | 0.000 | 1.000 | 3.624e-05 | 0 | 1.620e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | trained | 1.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | trained | 1.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 16 | trained | 1.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 4.489e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 0.01 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 0.01 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 0.1 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 0.1 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 1.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 1.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 10.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | synthetic_later_params | 10.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | trained | 1.0 | forced_base | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | trained | 1.0 | forced_latest | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | random | 32 | trained | 1.0 | forced_random | 16 | 3.052e-05 | 0 | 0.000 | 1.000 | 3.052e-05 | 0 | 2.284e-08 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 0.01 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 0.01 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 0.01 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 0.1 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 0.1 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 0.1 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 1.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 1.0 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 1.0 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 10.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 10.0 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | synthetic_later_params | 10.0 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | trained | 1.0 | forced_base | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | trained | 1.0 | forced_latest | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| audio | 5 | zero | 0 | trained | 1.0 | forced_random | 16 | 0 | 0 | 1.000 | 1.000 | 0 | 0 | 0 | True |
| vision | 1 | zero | 0 | none | 0.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | trained | 1.0 | forced_base | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | trained | 1.0 | forced_latest | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 4 | trained | 1.0 | forced_random | 16 | 3.433e-05 | 2.956e-05 | 0.000 | 0.000 | 2.766e-05 | 0 | 3.711e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | trained | 1.0 | forced_base | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | trained | 1.0 | forced_latest | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 8 | trained | 1.0 | forced_random | 16 | 2.575e-05 | 2.956e-05 | 0.000 | 0.000 | 2.003e-05 | 0 | 2.996e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | trained | 1.0 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | trained | 1.0 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | clustered | 16 | trained | 1.0 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.670e-05 | 0 | 1.908e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | trained | 1.0 | forced_base | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | trained | 1.0 | forced_latest | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 4 | trained | 1.0 | forced_random | 16 | 2.384e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 1.381e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | trained | 1.0 | forced_base | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | trained | 1.0 | forced_latest | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 8 | trained | 1.0 | forced_random | 16 | 2.670e-05 | 2.956e-05 | 0.000 | 0.000 | 2.480e-05 | 0 | 2.413e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | trained | 1.0 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | trained | 1.0 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | random | 16 | trained | 1.0 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.956e-05 | 0 | 1.910e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 0.01 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 0.01 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 0.1 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 0.1 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 1.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 1.0 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 10.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | synthetic_later_params | 10.0 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | trained | 1.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | trained | 1.0 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 2 | zero | 0 | trained | 1.0 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | trained | 1.0 | forced_base | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | trained | 1.0 | forced_latest | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 4 | trained | 1.0 | forced_random | 16 | 3.052e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.223e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | trained | 1.0 | forced_base | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | trained | 1.0 | forced_latest | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 8 | trained | 1.0 | forced_random | 16 | 3.338e-05 | 2.956e-05 | 0.000 | 0.000 | 1.907e-05 | 0 | 3.246e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | trained | 1.0 | forced_base | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | trained | 1.0 | forced_latest | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | clustered | 16 | trained | 1.0 | forced_random | 16 | 2.861e-05 | 2.956e-05 | 0.000 | 0.000 | 2.193e-05 | 0 | 2.045e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 0.01 | forced_base | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 0.01 | forced_random | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 0.1 | forced_base | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 0.1 | forced_random | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 1.0 | forced_base | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 1.0 | forced_random | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 10.0 | forced_base | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | synthetic_later_params | 10.0 | forced_random | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | trained | 1.0 | forced_base | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | trained | 1.0 | forced_latest | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 4 | trained | 1.0 | forced_random | 16 | 2.527e-05 | 2.956e-05 | 0.000 | 0.000 | 3.052e-05 | 0 | 1.923e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 0.01 | forced_base | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 0.01 | forced_latest | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 0.01 | forced_random | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 0.1 | forced_base | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 0.1 | forced_latest | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 0.1 | forced_random | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 1.0 | forced_base | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 1.0 | forced_latest | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 1.0 | forced_random | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 10.0 | forced_base | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 10.0 | forced_latest | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | synthetic_later_params | 10.0 | forced_random | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | trained | 1.0 | forced_base | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | trained | 1.0 | forced_latest | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 8 | trained | 1.0 | forced_random | 16 | 3.147e-05 | 2.956e-05 | 0.000 | 0.000 | 2.384e-05 | 0 | 2.230e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 0.01 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 0.01 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 0.1 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 0.1 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 1.0 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 1.0 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 10.0 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | synthetic_later_params | 10.0 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | trained | 1.0 | forced_base | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | trained | 1.0 | forced_latest | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | random | 16 | trained | 1.0 | forced_random | 16 | 2.480e-05 | 2.956e-05 | 0.000 | 0.000 | 2.098e-05 | 0 | 1.475e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 0.01 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 0.01 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 0.01 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 0.1 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 0.1 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 0.1 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 1.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 1.0 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 1.0 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 10.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 10.0 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | synthetic_later_params | 10.0 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | trained | 1.0 | forced_base | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | trained | 1.0 | forced_latest | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |
| vision | 5 | zero | 0 | trained | 1.0 | forced_random | 16 | 2.956e-05 | 2.956e-05 | 0.000 | 0.000 | 0 | 0 | 1.830e-08 | True |

## 7. Deviations and limitations

- **Compute-bounded evaluation (documented deviation):** the full Cartesian grid (211 vision / 271 audio cells per seed) is screened on a pre-registered 16-input subset of the fixed 500-input core set for every cell, with an audit input for every cell; the primary cell is evaluated on all 500 core inputs per seed. Running every grid cell on all 500 inputs with the unmodified dense versioned pass would cost ~tens of GPU-hours (single-forward timings: ~0.22 s vision / ~0.32 s audio versioned; ~0.07/0.10 s packed); this was not affordable in the P1 pass. All factor levels are covered and the A-vs-D/fp64 conclusions do not depend on the subset (screening variation is at fp32 rounding level).
- The all-dev-input extension for zero-fork and one random-F cell was not run: 6,080 audio / 21,703 vision dev inputs x 3 seeds x both passes is projected >10 GPU-h by itself; skipped as not affordable.
- Non-baseline adapter/read cells were verified bitwise identical to their structural baseline on one audit input per stream/seed (phase-1 block isolation); the subset metrics are therefore shared only after that explicit bitwise check. No cell differed.
- Later adapters are `synthetic_later_params` (random rank-16 LoRAs scaled to 0.01/0.1/1/10x the D1-calibrated 10% block-output-change scalar) plus the E03 trained phase-1 adapter reused as later delta; none were trained as phase-2 adapters.
- Conditions B/C/B' use one calibrated synthetic draw and one trained source draw on all 500 core inputs (E03b D1r used 5 random draws; this report does not re-estimate D1 confidence intervals).
- fp64 fixture uses factor-covering cells on short synthetic inputs (seed/stream checkpoint seed); it is a math fixture, not a dev-input estimate.
- bf16/fp16 were not tested: E03 diagnostics/packed correctness path is fp32 (phase-1 training used bf16 autocast, recorded in the checkpoint config; deployment validation here is fp32).

## 8. Compute

- GPU-h: 0.796 (run `E03c_snapshot_validation_20261219-0400_full`, duration 2866.5 s on NVIDIA RTX A6000); smoke/tests CPU 0 GPU-h.
- GPU used: physical GPU 6 only (`CUDA_VISIBLE_DEVICES=6`); left others untouched.

## 9. Decisions / next

- C1 exact-retention evidence set is satisfied for the genuine fork-only extension on trained checkpoints in both reference and packed passes, fp64 and fp32 deployment (within the fp64 1e-6 fixture tolerance; fp32 differences are rounding-level; audio packed is bitwise equal to A while vision packed/reference differ at ~1e-5 GPU rounding). No stop/violation was triggered.
- D1 `fork_only` should be reported as B' / `read_removal`, never as a genuine fork-only extension (historical outputs unchanged).

