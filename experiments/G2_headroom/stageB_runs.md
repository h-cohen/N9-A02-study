# G2 Stage B — run table (two parallel queues, 2026-12-19)

Governing read: `experiments/G2_headroom/{spec.md,cost_projection.md,stageB_decisions.md}` and `run.py`.
Hardware: physical GPU 0 (queue 1) and physical GPU 4 (queue 2), CUDA_VISIBLE_DEVICES=0/4; GPU 6 untouched by this brief. All CUDA launches checked for foreign compute before launch and startup-verified (alive, log startup line, GPU in use, no crash/OOM).

**Budget ledger:** GPU-h = `duration_sec / 3600` from each `experiments/results.jsonl` record (CUDA runs only; CPU fallbacks contribute 0 GPU-h, wall time noted). Total used **8.562611 GPU-h** of the brief 9 GPU-h; halted before next run (q2 vision B7) because projected 8.563 + 1.065 > 9.0. Remaining 0.437389 GPU-h. No run exceeded 9 GPU-h.

| run_id | arm | stream | status | best new-class dev mAP | epochs | GPU-h | retention result |
|---|---|---|---|---:|---:|---:|---|
| G2_headroom_20261219-0748_stageB_q1_01_visionB0_s0 | B0 | vision | failed | — | — | 0.030583 | n/a (no full checkpoint) |
| G2_headroom_20261219-0748_stageB_q2_01_visionB6_sched_s0 | B6 | vision | failed | — | — | 0.797167 | n/a (no full checkpoint) |
| G2_headroom_20261219-0752_stageB_q1_01b_visionB0_cpu_s0 | B0 | vision | ok | 0.6514535050218142 | 15 | 0.000000 | n/a (not a CoW retention arm) |
| G2_headroom_20261219-0821_stageB_q1_02_visionB1_s0 | B1 | vision | ok | 0.67845103086597 | 15 | 0.388722 | n/a (not a CoW retention arm) |
| G2_headroom_20261219-0839_stageB_q2_01b_visionB6_sched_s0 | B6 | vision | ok | 0.7042287562980338 | 15 | 0.743083 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-0845_stageB_q1_03_visionB2_s0 | B2 | vision | ok | 0.7059206891948292 | 15 | 0.441111 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-0911_stageB_q1_04_visionB8_s0 | B8 | vision | ok | 0.6541600392538368 | 15 | 0.406444 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0 | B6 | vision | INVALID_CONFIG (duplicate of B6 schedule; ledger status ok) | 0.7042287562980338 | 15 | 0.811194 | not run (invalid duplicate) |
| G2_headroom_20261219-0936_stageB_q1_05_visionB3_s0 | B3 | vision | ok | 0.7073309404810469 | 15 | 0.568778 | n/a (not a CoW retention arm) |
| G2_headroom_20261219-1010_stageB_q1_06_audioB0_s0 | B0 | audio | failed | — | — | 0.023667 | n/a (no full checkpoint) |
| G2_headroom_20261219-1014_stageB_q1_06b_audioB0_cpu_s0 | B0 | audio | ok | 0.4209547701764526 | 20 | 0.000000 | n/a (not a CoW retention arm) |
| G2_headroom_20261219-1014_stageB_q1_07_audioB1_s0 | B1 | audio | ok | 0.3430430182631269 | 20 | 0.576722 | n/a (not a CoW retention arm) |
| G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0 | B6 | vision | ok | 0.7018158992153941 | 15 | 0.831583 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-1049_stageB_q1_08_audioB2_s0 | B2 | audio | ok | 0.3912736383989886 | 20 | 0.538806 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-1104_stageB_q2_03_visionB6_fixedF8_s0 | B6 | vision | ok | 0.7031162013187017 | 15 | 0.789722 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-1121_stageB_q1_09_audioB8_s0 | B8 | audio | ok | 0.34697001965837715 | 20 | 0.338556 | blocked: retention_check.py requires B2,B6,B7,B8; B7 full checkpoint missing |
| G2_headroom_20261219-1142_stageB_q1_10_audioB3_s0 | B3 | audio | ok | 0.39446559572513334 | 20 | 0.543500 | n/a (not a CoW retention arm) |
| G2_headroom_20261219-1152_stageB_q2_04_visionB4_fixedF16_s0 | B4 | vision | ok | 0.7034179991663855 | 15 | 0.732972 | n/a (not a CoW retention arm) |

Notes / failures / deviations:
- **B0 pooled-indexing source bug:** both GPU launches failed at `src/cow/train/phase2.py:997` (`train_pooled[idx_t]` on CPU indexed by CUDA indices) after the feature pass. Retried once each on CPU (`--device cpu`, scientifically-equivalent device fallback, 0 GPU-h): vision B0 wall 2067.5 s, audio B0 wall 3428.7 s. Failed attempts consumed 0.030583 + 0.023667 = 0.054250 GPU-h. No source edits made.
- **CoW post-training history bug:** all CoW arms failed at `HistoryMetricsError` (`src/cow/train/phase2.py:1131`; inner `RuntimeError: expected scalar type BFloat16 but found Float` in `compute_history_subset` via `b5_forward` under bf16 autocast). The first vision B6 attempt failed after training (0.797167 GPU-h, no checkpoint saved) and was retried once with `--history-subset 0` (training/selection unchanged; skips only the post-training history report block). The same flag was applied to the remaining CoW arms (B2/B6/B7/B8) to prevent repeat failures. **Historical metrics fields are absent for CoW runs; post-hoc history metrics were not computed.**
- **Invalid duplicate config run:** `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0` launched without `--fixed-F 16` (driver state extra overwrite; its resolved config had `fixed_F=None`, budgets `[0,1,2,4,8,16]` and dev curve identical to the schedule run). It is marked invalid above; corrected retry is `..._1014_stageB_q2_02b_visionB6_fixedF16_s0` (0.831583 GPU-h). The invalid duplicate consumed 0.811194 GPU-h and is included in the 8.562611 total.
- **Retention check blocked:** `retention_check.py` requires checkpoint arguments for B2, B6, B7 and B8 together (arms loop is fixed); full-training B7 checkpoints were not produced because the queue stopped at the 9 GPU-h budget before vision B7. Therefore no valid `retention_check.py` call could be made on the existing full-training checkpoints (smoke checkpoints not used). No retention pass/fail is claimed.
- **Pending / resumable (queue_state.json halted=true):** q2 vision B7, audio B6 random schedule, audio B6 fixed-F=16, audio B4, audio B7. Queue 1 (all 10 runs) completed; queue 2 completed vision B6 schedule, B6 fixed-F=16, B6 fixed-F=8, B4. Next required run (vision B7 projected 1.065 GPU-h) exceeds remaining budget; resume requires budget extension. Queue state kept in `experiments/G2_headroom/queue_state.json`.
- **Config choices:** vision B4 used `--fixed-F 16` per `stageB_decisions.md` `B4(F=16)`; pending audio B4 left at default budgets (literal decisions line). B6 random-schedule runs use default stream budgets. Audio schedule includes 32; vision {0..16}.
- **Artifacts:** run dirs under `experiments/G2_headroom/runs/<run_id>/` (config.json, log.txt, pid, metrics where completed); checkpoints under `/data/hadar/n9-cow/ckpt/G2/<run_id>/best.pt` and `last.pt`; sha256 verified against `metrics.best_ckpt_sha256` for every completed checkpoint below.

Verified full-training checkpoints (`sha256` matches `metrics.best_ckpt_sha256`):

- `G2_headroom_20261219-0752_stageB_q1_01b_visionB0_cpu_s0`: `8b21c94e940f387bb9c55e6ed5c578d16b464fe1a8cc8675132b1c151089a900` (verified=True)
- `G2_headroom_20261219-0821_stageB_q1_02_visionB1_s0`: `7ff0c8b169e502dae6d718aca09f0217919191cf702f94b91ee154fd81940eaa` (verified=True)
- `G2_headroom_20261219-0839_stageB_q2_01b_visionB6_sched_s0`: `5215b485b0a23edbe56f924bee4eca0099d7fd55d5ae63fb1d85e83145d63fa5` (verified=True)
- `G2_headroom_20261219-0845_stageB_q1_03_visionB2_s0`: `5ed6fe8688fe2ac90cbdaee0cdc12ba1c476bbe9e7bf440761f9271c1e906e07` (verified=True)
- `G2_headroom_20261219-0911_stageB_q1_04_visionB8_s0`: `69c1b3cf9e8c3586c4c6ca919996c84922b5c87f8fb2e72aba0791573efdd713` (verified=True)
- `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0`: `6f62b13fd292549e599ed60a007a115f698262f818b8e2c68c6dc1c750764601` (verified=True)
- `G2_headroom_20261219-0936_stageB_q1_05_visionB3_s0`: `309ddfa0bcc00da2705367c66c563863a120ca54ee5feff18b85f486e08db851` (verified=True)
- `G2_headroom_20261219-1014_stageB_q1_06b_audioB0_cpu_s0`: `66b555672fa4b9e816b7eb490d87fbf340764b2ae36751c00ae128d8127dc5de` (verified=True)
- `G2_headroom_20261219-1014_stageB_q1_07_audioB1_s0`: `0e779ddab37e8125a9911b64bef25af4465effbf770980f75d368e481eec5574` (verified=True)
- `G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0`: `c308e7d728d2c13e157e143f0fa6a04e4f146501caf815ec7660ea256940edbf` (verified=True)
- `G2_headroom_20261219-1049_stageB_q1_08_audioB2_s0`: `1e2f26d5be9f1e0f1d1c945c6dc4dc4cf1f0595fb239cb0a2fc23cf74f494e7e` (verified=True)
- `G2_headroom_20261219-1104_stageB_q2_03_visionB6_fixedF8_s0`: `bbed5ddb3b621cc751991ef9d32ba6cf12b69eadbb92602592975a46a00018b3` (verified=True)
- `G2_headroom_20261219-1121_stageB_q1_09_audioB8_s0`: `4a8b1476afde06da86363a9fd349eb84b0df981f71a596b998a423c7065b7615` (verified=True)
- `G2_headroom_20261219-1142_stageB_q1_10_audioB3_s0`: `eb037792bd278cf4e675197fb79bd7152f54991407cc1d07a54a690cb4d63098` (verified=True)
- `G2_headroom_20261219-1152_stageB_q2_04_visionB4_fixedF16_s0`: `eac8a7b9e5889da7f6d890c99bea14bac80689c867ed6d0e88a38ebb953cb0c8` (verified=True)

No checkpoint exists for the three failed attempts (`..._0748_stageB_q1_01_visionB0_s0`, `..._0748_stageB_q2_01_visionB6_sched_s0`, `..._1010_stageB_q1_06_audioB0_s0`); their run dirs are retained.
