# EXPERIMENTS
<!-- One row per experiment. Details: experiments/<id>/spec.md (each points into docs/SPEC_N9-A04.md). Numbers: experiments/results.jsonl.
Status: planned -> impl -> review -> running -> done | stopped -->

| ID | Decision it informs | Status | Review | Run IDs | Key result | Next / stop |
|---|---|---|---|---|---|---|
| E00_setup | Environment, backbones, data, VERIFY items (spec §10.1, §4.1; recompute P2 table with verified token counts) | done (downloads running) | pass-with-notes (round 2) | E00_setup_20261210-2122_download_* | BEATs n=496 @10 s (pos_conv front end before attn; T1 input = encoder LN output; rel-bias reusable bitwise); ViT n=196+CLS; P2 table unchanged; tests 4 pass/3 GPU skipped | wait for downloads; BEATs official ckpt unverified (needs user browser download) |
| E01_compositions | Source-ID-disjoint splits, class pairs, controlled compositions + identity fixtures (§4.2–4.3, §10.2) | planned | | | | after E00 |
| E02_fixtures | Versioned forward pass; fixtures F0–F10 all pass (§5.1) — gate for any training beyond phase 1 | review | running | E02_fixtures_20261210-2338_full | F0–F9 pass both backbones (max diff ≤1.3e-6), F5 bitwise 10/10, F8 count exact, F10 bypass beats ~0.1 / vit ~1.1 logit; latency pending (no idle GPU) | review gate; then F8 latency on idle GPU |
| E03_phase1_diag | Phase-1 ckpts (2 variants x 3 seeds x stream), D0, D1 (§5.2–5.3); epoch timing + GPU-day projection (§10.5) | planned | | | | **STOP for research lead** |
| E04_stage2 | CoW-F advance (P1, Q2) and CoW-FC advance (§6.6), independently | planned | | | | **STOP for research lead** |
| E05_stage3 | H7, H3a/H3c, H3b, baselines, 2nd class order (Z7, Q1, Q3) | planned | | | | only on instruction |
