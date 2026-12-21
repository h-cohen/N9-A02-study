# Copy-on-write token states (CoW) — a negative result

**Study closed 2026-12-21.** Exemplar-free continual learning on compositional inputs (audio: FSD50K + BEATs; vision: COCO B40-C10 + ViT-B/16). All numbers are **development split, single seed, single class order**. The test split was never opened.

## Question
At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

## Answer: no, not in this program
CoW gives each phase a copy-on-write version of selected patch states; a reader reads the latest version at or before its own phase, so earlier phases are provably unchanged.

| Finding | Evidence (dev) |
|---|---|
| Exact retention holds | fp64 difference ≤ 8e-14 (192/192 cells); fp32 at noise floor, 0 violations in 1,452 cells (E03c) |
| Full attention leaks old information, the CoW read rule does not | mean \|Δlogit\| 0.68 audio / 0.18 vision vs exactly 0 (D1) |
| Sparse forks add nothing over a zero-fork register+LoRA control | B6−B2: vision −0.41 pp [−0.87, −0.09]; audio 0.00 [−0.24, +0.22] (G2) |
| Protected memory tokens and appended patch copies match CoW | B3−B6 +0.55 [−0.54, +1.76]; B4−B6 +0.16 [−0.07, +0.46] (vision) |
| Learned allocation ≈ random placement | B7−B6 −0.19 [−1.33, +0.53] (vision), +0.03 [−0.22, +0.38] (audio) |
| No historical forward transfer | G3 pilot, pre-registered stop rule fired: H1−H0 −0.04 pp [−0.88, +0.78]; learned selector collapsed to base reads |
| Latency cap (p95 ≤ 1.3× frozen, batch 1) not convincingly met | packed pass 8.1× vision / 3.7× audio; with CUDA graphs 1.1× / 0.6× vs an *eager* frozen reference but 2.1× / 1.2× vs a graph-captured one |
| Audio adaptation is flat | phase-1 LoRA+register 0.524 vs frozen 0.526 mAP; no audio arm beats a frozen pooled head |

What survives: the D0 loss decomposition (oracle ownership masks recover 43% audio / 57% vision of the physical loss; mask *location* matters; the deployable signal is no better than random), the exact-retention validation, and a dependence-aware multiway bootstrap (the old cluster bootstrap covered 34% vs 92% nominal-95 in simulation).

**Limits.** One seed and one class order; arms share one untuned recipe; the strongest exact baselines (IT-d, LST-w, L3A/ALMA heads) were not implemented. The G3 pilot ran only on the F=16 vision prefix. See `docs/FINAL_REPORT.md` for threats to validity, corrections (including a B7 selection artifact I introduced and withdrew) and the compute ledger (~22 GPU-h of the 40 GPU-h guard, plus E03 diagnostics).

## Where things are
| Path | Content |
|---|---|
| `docs/FINAL_REPORT.md` | complete findings, status and decision options |
| `docs/PUBLICATION_CLAIMS.md` | claims C1–C10 vs evidence |
| `docs/SPEC_N9-A02_v2.5.md` (+ v2.3/v2.4, `SPEC_N9-A04.md`) | protocols, amendments, `PROTOCOL_CHANGES.md` |
| `experiments/<id>/report.md` | per-experiment reports (E03 diagnostics, E03b/E03c, S1 stats, G0 integrity, G1/G1b latency, G2 screen, G3 pilot) |
| `experiments/results.jsonl` | one record per run; every reported number traces to a `run_id` |
| `src/cow/` | method, packed inference, arms, training, statistics; `tests/` |
| `EXPERIMENTS.md`, `RESEARCH.md`, `STATE.md` | registry, decision log, closing state |

## Reproduce
```bash
uv sync
uv run pytest tests            # CPU; GPU tests skip without CUDA
```
Data and checkpoints live outside the repo (`data/` symlink, `/data/hadar/n9-cow/`); `.env` needs `HF_TOKEN` (see `.env.example`). Experiment entry points are `experiments/<id>/run.py` (see each `spec.md`). Tags: `e03-final`, `pre-v2.5`, `v2.5-post-g2`, `study-closed`.
