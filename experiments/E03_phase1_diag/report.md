> **Q0 (verbatim, CLAUDE.md):** at zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

# Gate: E03 phase-1 diagnostics (Stage 1, spec §10.4)

Training-free report; no test split was read, no GPU was used for this report, and no new runs were made.

## 1. What ran

### 1.1 Phase-1 training (12 checkpoints, 3 seeds each)

All 12 final runs are valid. Best dev mAP (macro over base classes) per seed, mean ± sample std over seeds {0,1,2}:

| Stream / variant | Seed 0 | Seed 1 | Seed 2 | Mean ± std | Best epoch (s0, s1, s2) |
|---|---:|---:|---:|---:|---|
| Vision A (LoRA + register) | 0.796167 | 0.794641 | 0.794775 | 0.795194 ± 0.000845 | 1, 1, 2 |
| Vision B (frozen) | 0.700451 | 0.702212 | 0.701332 | 0.701332 ± 0.000881 | 2, 3, 3 |
| Audio A (LoRA + register) | 0.524228 | 0.530394 | 0.517054 | 0.523892 ± 0.006676 | 27, 20, 17 |
| Audio B (frozen) | 0.527544 | 0.524052 | 0.525830 | 0.525809 ± 0.001746 | 2, 2, 2 |

Source runs: vision A `E03_phase1_diag_20261211-2011_visionA_s0`, `...-2031_visionA_s1`, `...-2213_visionA_s2`; vision B `E03_phase1_diag_20261212-0430_visionB_s0`, `...-0507_visionB_s1`, `...-0516_visionB_s2`; audio A `E03_phase1_diag_20261214-0051_audioA_s0`, `...-0313_audioA_s1`, `...-0535_audioA_s2`; audio B `E03_phase1_diag_20261212-0519_audioB_s0`, `...-0528_audioB_s1`, `...-0537_audioB_s2` (all in `experiments/results.jsonl`). Final training loss is below the first-epoch loss in every run.

### 1.2 D1: 3-seed aggregate

Run `E03_phase1_diag_20261214-0923_aggregate_d1` (sources `...-0730_d1`, `...-0801_d1`, `...-0825_d1`; 95% grouped-bootstrap CI):

| Stream (n inputs) | (i) full attention mean \|Δlogit\| [95% CI] | (i) max [95% CI] | (ii) CoW read rule |
|---|---|---|---|
| Audio (6,080) | 0.680077 [0.673091, 0.687068] | 3.065293 [3.034000, 3.096939] | **0.0 exactly** (mean and max; bitwise, `ii_exact_zero=true`) |
| Vision (21,703) | 0.182983 [0.182221, 0.183753] | 0.916256 [0.911825, 0.920708] | **0.0 exactly** (bitwise, `ii_exact_zero=true`) |

D1(ii) was checked on 500 fixed inputs per stream per draw, 5 draws (seeds 0–4); all draws are exactly 0 for every training seed.

### 1.3 D0: 3-seed aggregate with grouped CIs

Latest aggregate run `E03_phase1_diag_20261215-0310_aggregate_d0` (CPU; sources seeds 0–2: `E03_phase1_diag_20261214-2042_d0`, `...-2220_d0`, `...-2252_d0`; 95% family-clustered bootstrap, 2,000 resamples, seed 0; per-stratum CIs resample only the families present in that stratum). The aggregate was re-run 2026-12-15 with the faster bootstrap and the stratum-CI fix (equivalence test `tests/test_aggregate_fast.py`). old vs new aggregate_seeds compared on the full audio records at n_boot=4: max abs diff 1.1e-16 (research lead check, 2026-12-15); test uses atol=1e-10. The earlier aggregate `E03_phase1_diag_20261215-0252_aggregate_d0` had per-stratum CIs equal to the overall CI; point estimates are unchanged. A prior 00:10 aggregate attempt (`E03_phase1_diag_20261215-0010_aggregate_d0`) left an empty run dir and no metrics/results record.

Overall (n=6,080 audio pairs / n_cls=29 defined; n=21,703 vision pairs / n_cls=40):

| Stream | Mask | a | Evidence b−a [95% CI] | Interference c−b [95% CI] | Restriction c−d [95% CI] | Physical d−a [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| Audio | orc | 0.445105 | 0.008620 [0.006400, 0.010951] | 0.009470 [0.007204, 0.011830] | -0.013589 [-0.016424, -0.010992] | 0.031678 [0.027617, 0.035678] |
| Audio | ofit | 0.445105 | 0.020677 [0.015834, 0.025234] | 0.010396 [0.007463, 0.013351] | -0.000605 [-0.004444, 0.003161] | 0.031678 [0.027617, 0.035678] |
| Audio | random | 0.445105 | 0.000310 [-0.002841, 0.003534] | 0.027901 [0.023848, 0.031659] | -0.003468 [-0.006000, -0.000873] | 0.031678 [0.027617, 0.035678] |
| Vision | orc | 0.141720 | 0.010431 [0.009683, 0.011229] | 0.007686 [0.007089, 0.008246] | -0.023637 [-0.024913, -0.022384] | 0.041754 [0.040114, 0.043367] |
| Vision | ofit | 0.141720 | 0.051420 [0.049670, 0.053229] | 0.047993 [0.046318, 0.049620] | +0.057659 [+0.055880, +0.059528] | 0.041754 [0.040114, 0.043367] |
| Vision | random | 0.141720 | 0.044929 [0.043518, 0.046388] | 0.049128 [0.047681, 0.050570] | +0.052303 [+0.050835, +0.053782] | 0.041754 [0.040114, 0.043367] |

- **O-fit vs oracle vs random claims:** in vision, O-fit claims are worse than random (restriction +0.057659 vs +0.052303) and far from oracle (-0.023637); in audio, O-fit is indistinguishable from zero (-0.000605, CI crosses 0), random is slightly negative (-0.003468), oracle is negative (-0.013589). O-fit is not a usable deployable claim signal as configured; CoW-F (forks only) is unaffected.
- **Audio strata (separable vs overlapping), stratum-specific 95% CIs:** physical loss is larger for separable than overlapping pairs (0.036724 [0.031644, 0.041804] vs 0.013633 [0.008787, 0.018378], non-overlapping CIs); oracle restriction cost is -0.016441 [-0.019844, -0.013165] (separable) vs -0.001445 [-0.005343, 0.002526] (overlapping; crosses 0). O-fit restriction cost is likewise positive for overlapping (+0.013850 [0.008368, 0.019796]) and negative for separable (-0.006426 [-0.012157, -0.001076]).
- **Vision strata, stratum-specific 95% CIs on physical loss:** it rises with occlusion for both overlap classes: overlapping 0.036675 [0.034032, 0.039354] at occ0, 0.038880 [0.034229, 0.044150] at occ1–30, 0.052161 [0.046749, 0.058217] at occ30–60; separable 0.037569 [0.035398, 0.039864] at occ0, 0.039914 [0.037036, 0.042831] at occ1–30, 0.053074 [0.049612, 0.056626] at occ30–60. Oracle restriction cost is negative in every vision stratum: overlapping -0.022271 [-0.024442, -0.020244], -0.022856 [-0.025804, -0.020030], -0.026025 [-0.029626, -0.022389]; separable -0.021804 [-0.023501, -0.020270], -0.023158 [-0.025409, -0.020956], -0.025968 [-0.028438, -0.023503] (occ0, occ1–30, occ30–60).
- **Recovery ratios (DESCRIPTIVE only, ratio of mean oracle restriction cost to mean physical loss; not a gate or claim):** audio 42.90% (0.013589/0.031678), vision 56.61% (0.023637/0.041754); audio by stratum: overlapping 10.60%, separable 44.77%.

### 1.4 Variant B (frozen)

Mean ± sample std over seeds {0,1,2} from D0 runs `...-2042_d0`, `...-2220_d0`, `...-2252_d0` (n=6,080 audio / 21,703 vision; spec reports a, d, d−a only):

| Stream | a | d | Physical d−a |
|---|---:|---:|---:|
| Audio | 0.414779 ± 0.001633 | 0.453655 ± 0.001484 | 0.038877 ± 0.000160 |
| Vision | 0.193390 ± 0.001468 | 0.254684 ± 0.002498 | 0.061294 ± 0.001127 |

## 2. Verdicts against the v2.3 spec criteria

- **Success: PASS.** 12 valid checkpoints with dev mAP; D0 table complete for both modalities, 3 masks (3 seeds; Variant B too); D1 table with (ii)=0.
- **Sanity:** final smoke runs pass under 10 min (16.3–294.8 s); earlier smoke iterations failed/overran during debugging and were superseded. Loss decreased in all 12 runs. D1(ii) is exactly 0 (pass). D0 identity (`M=all`: b=a, c=d) is covered by `tests/test_diag.py` and the runtime restriction check passed on 64 pairs each final seed (fp64 max |diff| 9.95e-14–1.43e-12, tolerance 1e-9). Dev mAP A ≥ B **fails in audio on seeds 0 and 2** (0.524228 < 0.527544; 0.517054 < 0.525830; seed 1 A > B); reported as required, not a stop.
- **Expected ranges (informational):** audio base dev mAP 0.524–0.526 (range 0.5–0.85); vision 0.701–0.795 (range 0.6–0.9).
- **Failure / stop criteria:** no test split was read; D1(ii) = 0; D0 identity/restriction checks pass; no NaN divergence; no seed is >5 points below the frozen variant (vision A is 9.2–9.6 points above B per seed; audio A differs by <1 point). Compute 58.91 GPU-h is below the 75 GPU-h guard.
- **Audio phase-1 adaptation is flat:** audio A 0.523892 ± 0.006676 vs audio B 0.525809 ± 0.001746 (A−B = −0.001917). Accepted by the research lead; see docs-to-be `PROTOCOL_CHANGES`: **no recipe probe**.

## 3. Archive

- **Git:** HEAD `4d4c73242002445a69c271df409c3f1991f2c5de` ("E03 phase-1 checkpoints + D1 complete, D0 seeds 0-1; pause for handoff"); run records carry `git_commit` `69e409c` or `4d4c732`. At report time the E03 finalization changes (code, report, results) are uncommitted; commit/push/tag `e03-final` remains for Step 2.
- **Phase-1 checkpoints:** `/data/hadar/n9-cow/ckpt/E03/<run_id>/{best,last}.pt` (best used in all diagnostics):

| Run ID | sha256 best.pt | sha256 last.pt |
|---|---|---|
| `E03_phase1_diag_20261211-2011_visionA_s0` | `dd34fcf8e6e3c29e60ff5d9d364aa6e483086380f299dbcb4b46648284225da3` | `db3918fd5040eea17ae3c69cbcef9a3ac647f1b49d99b3f6169bd741149861c8` |
| `E03_phase1_diag_20261211-2031_visionA_s1` | `3ef82daf688d74da2a2ba0b89aaa09e778f5f90f685661142e46a171f40de910` | `083a5421175a4af16e5a6f156140f753c9de33a22212b2cde40b15671a00f1df` |
| `E03_phase1_diag_20261211-2213_visionA_s2` | `ca614dd1013257e9ac430c04a7ad16ccd6bf6d443d12a5d3adf98cd60f1a5873` | `c489e05d21503e3d52f34678ed1d8c43f72a5a9b154b78344a1a4a2607fb2d79` |
| `E03_phase1_diag_20261212-0430_visionB_s0` | `459cbcad25eeb32833fc2cc8658cc55d5e026a3460d0d75f52d7d16c4a1842c5` | `adfa462ecd1cb604b27ce03f866a97ddbc5c6f3762b69887aa5353c13363d801` |
| `E03_phase1_diag_20261212-0507_visionB_s1` | `62e55660aeec9faf40de7e615f04b0990b375c340f80bce014e3de40bda39841` | `fdf275d1163851a6835a4d30b305feca27e1c02ef72abe3472a9e805186f54ac` |
| `E03_phase1_diag_20261212-0516_visionB_s2` | `6ff7f69187b21905995a95c6682322e49715c276fa3ccc2e2f225f60d7bf8616` | `a90b0d83107dc0edc51c2969d39be0b963c7007afd6878540f6a566a991e275a` |
| `E03_phase1_diag_20261214-0051_audioA_s0` | `d768e1dc5b0e0bb396e1695eadb7f16992485fb9dfa7650e1ad727696658b41b` | `efd65c4a9e56c13d65e3e874c1f11c2b3eb153b6ab04dd0b895f8794fdf5f72f` |
| `E03_phase1_diag_20261214-0313_audioA_s1` | `d81cf7f49f0b4be3101d2cb2b74e0d2f2e19e9bce0ee3b5c14a4e0a67f33c9ea` | `41c8a9b422d34a45d5fb455984463d6aa31830bb6b57806506cd322d0e2fb9f8` |
| `E03_phase1_diag_20261214-0535_audioA_s2` | `48c563f3478359ef13d1e78298c7f746e83dbaf84e295d6c56e60e52e365ec2a` | `ffa729574fed227728a994ab8ff22bea496a4273fbe5b43732dfd145e37a82f5` |
| `E03_phase1_diag_20261212-0519_audioB_s0` | `6f91f16e4cdbb694da2e162ea0642c4682de30f3042b002eade082ee0b8609d6` | `19b997255d85cc7af35cebe0b5a4875bad5ac0f67d4885ae4fb540b7735dd482` |
| `E03_phase1_diag_20261212-0528_audioB_s1` | `c7dd3bcc00480d2842f553b646b2b33a938de1cdb7128d46abb5969a4fc30bcb` | `d89f3875b0a1e6860bacbd41a7143dc4d99ae193f211e090ea7eac00dd77b8fe` |
| `E03_phase1_diag_20261212-0537_audioB_s2` | `627ef5b2b69d4c71b3674c3e73de7e950b50b164e27894fb7bc8d97ffbac0dcc` | `8486b3b0748955e3e9efbe3b6d5e275ef0b9c1aea3d1eccfe223c85e5f094f66` |

- **O-fit artifacts:** `/data/hadar/n9-cow/ckpt/E03/ofit_audio.pt` sha256 `055c196800c9d526105a360171db5f60617ba93318786b5f001aad1850b9cc7d`; `ofit_vision.pt` sha256 `efb3a3bed651de6c12c6f3918212d6c5fb600ae779d0af1ffd746f6a5c47d375` (LSL diagonal GMM K=16, seed 0; audio 200,000/200,000 patches from 512/512 inputs; vision 100,352/100,352 patches from 512/512 inputs).
- **Preprocessing / cache:** `experiments/E03_phase1_diag/cache_manifest.json` sha256 `47ac650a39256aa1091b722cd659d87b79284bc6bf1d2fe8a36695741d70a9e4` (manifest itself has counts/sizes but no content hashes). Computed here: vision_train.npy `5ea71ecd709c8bc3937330e9a4e842312f62aaa9474e991b4d47de71b1f54c26`; vision_dev.npy `018e52b31608041b8390607c0b17dc67ab98e045bee5acb48eef3417af4acea1`; audio16k sorted-tree sha256-of-`sha256sum` list `03aeeb9bc7cb6545850e464f12f89b7b7adf95a64a5b4e049b971698d1ed1404` (audio cache: 17,009 items / 14,954 built, 6.84 GB, 2,032.8 s; vision train: 95,168 items, 14.33 GB, 38.4 s; vision dev: 12,039 items, 1.81 GB, 6.4 s).
- **Manifests:** `experiments/E01_compositions/streams.json` `a959b698ceca539ff2d3cea3deffcfac8dbe2fc65a399f978b157efea2852b8b`; `pairs.json` `5ab17699db20bd3d82c85491ad62a7b2c538eafcd1265db52a6149a802aa1db1`; `audio_families.csv` `489d05fda74eda2af2920f9fc65b288b2d32128edb4b204ed5d44dc1c101d26f`; `vision_families.csv` `892acdfe23987fac84ee0030da7abe7cdddddeae2db95295d8ca61655afbcf4c`; `overhang_families.csv` `881d4248c3963d97fccb1a0ad99745d92bd8fdb75d38b44913bd0a8f2759e04d`. E03 code: `build_caches.py` `d1fc4c1fffe8afa619af1a9bb5f5cbb02f2aee69d906ec24a5e2928cad9ac01c`; `diag.py` `502086d0b074569f2508fdd04543c366234fb684aea66ca20205ce9c5d7a3fec`; `train.py` `698ee505feb194921de1a9c80383849b7dfdbb41a5d884d77dc049f06a88138d`;
- **Configs and seeds:** every run has `experiments/E03_phase1_diag/runs/<run_id>/config.json` (e.g. D0 seed 0 `...-2042_d0/config.json` sha256 `c8121b62cb992276d8045caf3c4c5dbfb9c1847941e6ae6ac45036c0a31ea747`; D1 seed 0 `...-0730_d1/config.json` `f28e6f8245361f1b0bddfc7dcc381e19a9db58c6e0ba991d9432a38bac2f8b79`; aggregate D0 `...-0252_aggregate_d0/config.json` `22358d3ae8db423af689941a0be2ca28efe91302c437ab90f29b9037173e9177`). Training seeds 0,1,2; D1 draw seeds 0–4; O-fit/GMM seed 0; bootstrap seed 0, 2,000 resamples.
- **Per-example predictions:** `runs/<run_id>/records.json` for each diagnostic seed run (JSON per stream; D0 per-pair ~181 MB: `E03_phase1_diag_20261214-2042_d0`, `...-2220_d0`, `...-2252_d0`; D1 per-input ~3.27 MB: `...-0730_d1`, `...-0801_d1`, `...-0825_d1`). Earlier reruns `1501/1623/1836` also have `records.json`; aggregate runs have no `records.json`; training runs have no per-example predictions.
- **BEATs mirror:** `lpepino/beats_ckpts/BEATs_iter3_plus_AS2M.pt` @ HF commit `5b53b0404df452a3a607d7e67687227730e5bad1`, size 361,499,833 bytes, sha256 `d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34` (`experiments/E00_setup/verify.md`); official OneDrive file not obtainable, identity unverified.
- **INVALID superseded audio evaluations (train-clip "mAP 1.0" bug):** `E03_phase1_diag_20261212-0210_audioA_s0` (dev mAP 0.999992), `E03_phase1_diag_20261212-0213_audioA_s1` (1.0), `E03_phase1_diag_20261212-0420_audioA_s2` (1.0) — **INVALID**; their checkpoints and downstream D0 runs (`20261212-0550_d0`, `20261212-0801_d0`) are superseded/invalid. Do not use them.

## 4. Compute

- **Sum from `experiments/results.jsonl`** (duration_sec/3600 over E03 GPU records): **58.905 GPU-h** total. Breakdown: 55.970 non-smoke/non-timing ok + 0.711 non-smoke failed + 1.848 smoke (ok+failed) + 0.376 timing probes. CPU aggregate runs add 0 GPU-h.
- **E03 spent so far:** 58.905 GPU-h by ledger sum (queue-tracked GPU jobs 57.13 GPU-h; 75 GPU-h guard not reached). **New spending (this report): 0 GPU-h.**
- **Reconciliation:** 50.7 GPU-h in the research-lead brief / `STATUS_2026-12-14.md` is a 17:30 snapshot while D0 seed 1 was still running; queue log shows 51.16 at D0 seed-1 completion (17:47), then +5.97 for D0 seed 2 and D0B variants = **57.13** at 00:10 (queue log line 659; CPU aggregate 02:52 adds 0). 57.13 vs ledger 56.682 (non-smoke/non-timing) differs by 0.45 GPU-h, explained by queue per-job wall-clock/prior rounding vs ledger `duration_sec`: R1 38.622 vs 38.412 (+0.210), R3 9.732 vs 9.631 (+0.101), prior 48.40 vs 48.354 (+0.046), D0 1501/1623 2.76 vs 2.733 (+0.027), final four jobs 5.97 vs 5.906 (+0.064). Ledger 58.905 is 1.77 higher because it also includes smoke (1.848) and timing probes (0.376).

## 5. Deviations and decisions

**Deviations / caveats:**
- Queue was restarted after handoff; the first relaunch mistakenly reset to 24 jobs and was killed within 1 min with no job launched (queue.log 2026-12-14 18:13:04→18:13:42), then restarted with the 5 intended jobs. The 2026-12-15 00:10 aggregate attempt was aborted/empty and re-run at 02:52 with the faster bootstrap.
- Aggregate bootstrap was sped up in `src/cow/diag/d0.py` and `src/cow/diag/d1.py`; equivalence is tested in `tests/test_aggregate_fast.py` (passes; `atol=1e-10` in test). Old (git HEAD) vs new `aggregate_seeds` compared on the full audio records at n_boot=4: max abs diff 1.1e-16 (research-lead check, 2026-12-15). Superseded aggregate runs kept for provenance: `...-0252_aggregate_d0` (stratum CIs wrong) and `...-0305_aggregate_d0` (first fix missed families in several strata); `...-0310_aggregate_d0` is the valid one.
- per-stratum aggregate CIs were wrongly the overall CI in the first aggregate (run E03_phase1_diag_20261215-0252_aggregate_d0), fixed and re-run, point estimates unchanged.
- `diag.py` still writes huge `per_input` arrays into `experiments/results.jsonl`: lines 120, 122 and 123 (the three D1 ok runs; line 121 is a compact failed D0 line) are ~3.27 MB each. **Not fixed** in code or data; this report did not edit results.jsonl. Scientific metrics are unaffected; ledger bloat remains.
- D1(ii) was evaluated on the fixed 500-input subset per stream per draw (pre-registered deviation from "all inputs", RESEARCH.md 2026-12-11); 5 draws seeds 0–4.
- Audio phase-1 adaptation is flat (A 0.523892 vs B 0.525809); accepted by research lead, no recipe probe (docs-to-be `PROTOCOL_CHANGES`).

**Decisions needed from research lead:**
1. O-fit: keep as specified for CoW-FC, or allow a better deployable ownership signal before CoW-FC experiments (CoW-F unaffected).
2. Optional: obtain official BEATs checkpoint for provenance verification (mirror identity still unverified).
