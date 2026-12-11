# EXPERIMENTS
<!-- One row per experiment. Details: experiments/<id>/spec.md (each points into docs/SPEC_N9-A04.md). Numbers: experiments/results.jsonl.
Status: planned -> impl -> review -> running -> done | stopped -->

| ID | Decision it informs | Status | Review | Run IDs | Key result | Next / stop |
|---|---|---|---|---|---|---|
| E00_setup | Environment, backbones, data, VERIFY items (spec §10.1, §4.1; recompute P2 table with verified token counts) | done (downloads running) | pass-with-notes (round 2) | E00_setup_20261210-2122_download_* | BEATs n=496 @10 s (pos_conv front end before attn; T1 input = encoder LN output; rel-bias reusable bitwise); ViT n=196+CLS; P2 table unchanged; tests 4 pass/3 GPU skipped | wait for downloads; BEATs official ckpt unverified (needs user browser download) |
| E01_compositions | Source-ID-disjoint splits, class pairs, controlled compositions + identity fixtures (§4.2–4.3, §10.2) | impl (part A rebuild) | A: R1 CHANGES_REQUIRED (hierarchy unpinned/inconsistent with FSD50K smearing; log-mel missing BEATs scaling; smoke overwrote artifacts) | E01_compositions_20261211-0104_partA (superseded) | COCO split/order and vision pairs verified OK; audio stream + pairs being regenerated | rebuild A -> review R2 -> part B |
| E02_fixtures | Versioned forward pass; fixtures F0–F10 all pass (§5.1) — gate for any training beyond phase 1 | impl | R1 CHANGES_REQUIRED (pool-head bug, F6 not a real snapshot, F8 latency unimplemented but reported PASS) | E02_fixtures_20261210-2338_full (superseded: its F8 'pass' covers the count only) | R1: refs independent, read rule/claim/K-V producer/own-register correct; injected violations move F1/F3 by ≥3.8e-3 | fixes in progress (fp64 fixtures, pool+own modes); review round 2 next |
| E03_phase1_diag | Phase-1 ckpts (2 variants x 3 seeds x stream), D0, D1 (§5.2–5.3); epoch timing + GPU-day projection (§10.5) | planned | | | | **STOP for research lead** |
| E04_stage2 | CoW-F advance (P1, Q2) and CoW-FC advance (§6.6), independently | planned | | | | **STOP for research lead** |
| E05_stage3 | H7, H3a/H3c, H3b, baselines, 2nd class order (Z7, Q1, Q3) | planned | | | | only on instruction |
