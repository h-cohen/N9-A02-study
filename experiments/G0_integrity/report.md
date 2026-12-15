> **Q0 (verbatim, CLAUDE.md):** At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

# Gate: G0 integrity audit

Spec: `docs/SPEC_N9-A02_v2.4.md` §R1.2, §S1. Training-free, CPU only. ID manifests/CSV/JSON and run metadata only; no audio/image content or test-split annotation/content was opened. Re-runnable script: `experiments/G0_integrity/audit.py` (run: `uv run python experiments/G0_integrity/audit.py --verify-d0-records`); tables in `ids/`; machine summary in `audit_summary.json`.

## 1. Which families / members did D1 (and D0) use?

**D1 audio:** 6,080 inputs = **2 renders × 3,040 dev families** — exactly as the spec hint. E01 `audio_families.csv` has 6,080 families = 3,040 dev (76 pairs × 40) + 3,040 test. `build_d1_pairs` reads only `split=="dev"` (`src/cow/diag/common.py:230-239`, `experiments/E03_phase1_diag/diag.py:286-293`) and takes members `"11"` and `"01"` for each dev family. Actual `records.json` group sequences of all three D1 seed runs (`...-0730_d1`, `...-0801_d1`, `...-0825_d1`) match the 3,040-dev-family list in order (6,080 audio / 21,703 vision); zero test families. **[ran: records.json + configs; code: diag.py:286-293, common.py:230-239]**

**D0 audio:** same 3,040 dev families, two pairs per family (old: u=`10`, y=`11`; absent: u=`00`, y=`01`) = 6,080 pairs, using all four renders `00/01/10/11`. **[ran: D0 final records ...-2042/2220/2252, n_pairs 6,080 audio; code: diag.py:234-256]**

**Vision:** D1 uses 21,703 dev composite rows from 6,840 dev families (all dev rows; E01 has 6,840 dev + 6,840 test families, 21,703 dev rows vs 21,895 test rows). D0 uses the same 6,840 dev families / 21,703 rows; Variant B is evaluated on those same dev pairs (`D0.run_d0_frozen` in the same seed runs). **[ran: configs/metrics/records; code: diag.py:257-302, common.py:242-260]**

## 2. Is the 500-input exactness subset shared with the full-attention arm?

**Yes.** D1(i) full attention runs on **all** 6,080 audio / 21,703 vision dev inputs (`src/cow/diag/d1.py:151-171`). D1(ii) chooses 500 indices once via `np.random.default_rng(0).choice(N, 500, replace=False)`, sorted (`d1.py:138-142`), and that same `ii_idx` is reused for **every draw s=0..4** (`d1.py:163-190`). `records.json` confirms the 500 finite-`ii_mean` indices are identical across all three training seeds and equal the RNG-0 500 indices for both streams (audio 500/6,080; vision 500/21,703). Every subset ID is therefore contained in the full-attention arm's input set; there is no separate 500-input full-attention list. **[ran: records.json finite masks; code: d1.py:138-190; table: `ids/d1_ii_500_subsets.csv.gz` (5,000 rows = 500 IDs × 2 modalities × 5 draws)]**

## 3. Did any test-split ID enter training, checkpoint selection, or fitting (incl. O-fit)?

**No.** Loader split inventory (`ids/loader_inventory.csv`; evidence = code + run configs + cache manifest + records):
- Phase-1 training: audio train `phase_clips["0"]` 12,839 (FSD50K train); audio dev FSD50K `dev.csv split=="val"` 4,170; vision train 95,168 (train2017 hash-train, ≥1 base class); vision dev 12,039 (train2017 hash-dev). `data.py:30-48` `_guard_path` blocks `eval.csv`, `eval_audio`, `instances_val2017`, `val2017`; caches: `cache_manifest.json` vision_train 95,168 / vision_dev 12,039, audio 17,009 = 12,839+4,170, no test. **[ran: configs, cache_manifest, logs; code: train.py:175-234, build_caches.py:47-76]**
- Checkpoint selection: `src/cow/train/trainer.py:276-289` computes dev mAP on `dev_items`/`dev_source` (the dev lists above) and keeps the best-dev-mAP epoch. The three early audio-A runs (`0210/0213/0420`) had a superseded train-as-dev mAP bug (ledger notes), not test, and are excluded/invalid; final 12 checkpoints are valid. **[ran: configs/metrics, ledger; code: trainer.py:276-289]**
- D0/D1: `load_audio_families` / `load_vision_families` filter `split=="dev"` (`common.py:230-260`). Final D0 record group orders match dev manifests for 6,080 audio / 21,703 vision (`--verify-d0-records` true for ...-2042/2220/2252); D1 records match dev manifests for all 3 seeds. **[ran: records.json; code: diag.py:234-302]**
- O-fit (`...-1947_ofit`): audio positive = inc1 **train** stems (1,016 pool), negative = all FSD50K **train** clips from `dev.csv split=="train"` (36,796); vision positive = inc1 images in **train** split (21,934), negative = all `streams.vision.splits["train"]` (106,248). No test. **[ran: metrics; code: diag.py:140-164; table: `ids/ofit_fit_pools.csv.gz`]**
- D1 calibration (first 64 dev inputs), D1(ii) 500 dev subset, random masks, grouped bootstrap, aggregates (read only dev `records.json`), timing probes (`train`+`dev` loaders; "ok_contaminated" = GPU utilization, not data) — all dev/train only. Test IDs exist only as E01 part-B test manifests/renders built for future evaluation; no E03 loader reads them. **[ran: configs/results/queue logs; code: timing.py:143-167,280-325]**

## 4. Cross-split source overlap (any role, any split pair)

**Recorded sources: zero overlaps.** `ids/source_overlap_matrix.csv` checks all 42 role pairs across train/dev/test per modality and finds `n_overlap=0` for every pair: audio train-dev (6 role pairs), train-test (10), dev-test (15); vision train-dev (3), train-test (2), dev-test (6). By split/role, unique recording counts:
- **Audio clip IDs:** train old `train_stem` 16,866, background `train_background` 1,565; dev old 1,057, new 126, background 181; test old 1,357, new 226, background 390, overhang-old 67, overhang-new 75. No clip appears in >1 split or >1 role across splits. Uploader metadata: train-dev share 235 uploaders among these role sets (E01 full-split limitation 926); train-test 0; dev-test 0.
- **Vision COCO image IDs:** train `train_image` 106,248; dev old/target 4,538, donor 2,031, background/absent-host 5,230; test old/target 2,968, donor 987. No image ID appears in >1 split. Within-split reuse exists (e.g., dev old∩donor 700, old∩background 1,887, donor∩background 924; test old∩donor 550) — not cross-split.
- Caveat: test vision old-absent `absent_image` is blank in `vision_families.csv` (test rows copied verbatim by `rerecord_absent_hosts.py`), so test background IDs cannot be enumerated from CSV; E01 `build.py:773` draws them from the same split pool (`all_ids[split]`), so cross-split overlap is impossible by construction but the per-ID count is unverified.
**[ran: manifest/streams/metadata CSVs+JSON; tables: `ids/sources_by_split_role.csv`, `ids/source_overlap_matrix.csv`, `ids/families_renders.csv.gz`]**

## 5. §S1 classification

**Row 1 — D1 (and every other diagnostic) used dev data only.** Deciding evidence: loader inventory all train/dev for training/checkpoint/O-fit/D0/D1; run configs and metrics (audio dev 6,080 D0/D1 inputs, vision dev 21,703; full dev n_train/n_dev); cache counts; records group order matches dev manifests; zero test loader calls; zero cross-split source overlap for recorded sources. **At best row 1** because two things are not fully enumerable from IDs: (i) vision test background/absent-host IDs are not recorded in the CSV (same-split by construction, see caveat); (ii) per-draw D1(ii) item IDs are not separately stored in logs/records (only one aggregated finite mask per input; identical subset across draws follows from `d1.py:139-190` and is proven across the 3 seeds). Nothing suggests rows 2–4. **Cross-split source overlap is reported separately above: recorded overlap is 0, so the recorded test sources are independent of dev; audio dev-test uploaders 0 too.**

**O-fit repeated-ID note (spec §R1.5):** final `...-1947_ofit` samples 512 positive and 512 negative inputs per modality with `rng=0`, each list unique, but **11 audio clip IDs and 1 vision image (231,534) appear in both positive and negative pools** (negative pool is label-agnostic all-train, so it contains future/inc1 train examples too). Audio GMM uses 200,000 patches per pool → only the first 404 of 512 sampled inputs per pool contribute patches (each 496 patches; last partially), while vision uses all 512 (512×196=100,352 < 200,000). No test IDs in either pool. **[ran: metrics + reproduced RNG sampling; code: diag.py:140-170]**

## 6. Row 2 action

Not applicable (row 1). No affected results to relabel; no replacement confirmation split proposed. If future confirmation data is built, re-check source IDs across every role against `ids/sources_by_split_role.csv` (including unseen vision test background hosts) per §S1 Source independence.
