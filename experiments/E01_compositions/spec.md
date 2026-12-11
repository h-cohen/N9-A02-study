# E01_compositions — streams, source-disjoint splits, class pairs, controlled compositions

## Decision and claim
- Decision this informs: fixes the A-gen and V-coco streams, the splits and the class pairs **before any model score** (§4.2), and produces the controlled compositions used by D0/D1 (E03) and Stage 2 (E04).
- Why smallest: data only, CPU, no models. The only model-free statistics allowed are class-average log-mel spectra (audio pairs) and mask co-occurrence (vision pairs).
- Project spec: `docs/SPEC_N9-A04.md` §4.2, §4.3, §4.4 (O-orc only here), §8 (resampling units). Decisions resolving gaps in the spec are in RESEARCH.md, 2026-12-11 entries; they are restated below and are binding.

## Data
- FSD50K at `$N9_DATA/fsd50k/` (dev 40,966 / eval 10,231 clips, 200 classes, 44.1 kHz). COCO 2017 at `$N9_DATA/coco/` (train2017, val2017, instances annotations).
- Outputs go under `$N9_DATA/derived/E01/` (large) and `experiments/E01_compositions/` (manifests, stats, small CSV/JSON).

## A. Streams and splits (part A)
**A-gen (audio).**
- Splits: train = FSD50K dev `train`; dev = FSD50K dev `val`; test = FSD50K eval. Check source disjointness with the metadata (uploader / Freesound ID). If dev/eval or train/val share uploaders, report the overlap counts and **stop** (do not re-split).
- Resampling to 16 kHz mono for BEATs, at load time or cached under `$N9_DATA/derived/`.
- **Stem** for class c: a clip whose label set, after removing the ancestors of c in the FSD50K vocabulary hierarchy, is exactly {c}. Trim it to the active region (frame-RMS above −40 dB re clip peak, with 50 ms padding).
- **Class selection (50 classes).** Use leaf classes only. A class is eligible if it has at least 30 stems in train, 10 in dev and 10 in test. Rank eligible classes by train stem count, take the top 50, then randomly order them with numpy seed 0 into base (30) + 4 increments × 5. If fewer than 50 are eligible, report the count and **stop**.
- **Phase training data (multi-label CIL):** phase p uses the train clips with at least one label in C_p, with labels restricted to C_p. Evaluation uses all dev/test clips and all classes seen so far. Restrict labels with ancestor propagation as FSD50K does.
- **Backgrounds:** FSD50K clips of at least 10 s whose label set (with ancestors) shares nothing with the 50 stream classes, their ancestors or their descendants, drawn from the same split as the family. Report the pool sizes per split.

**V-coco (vision).**
- Order: L3A VOC-first (`scut-zx/L3A@1067bbd`, `coco_loader.py:14-32`, as recorded in E00 verify.md). Base = first 40, then 4 × 10. Second order (alphabetical) is written now but not used until Stage 3.
- Splits by image ID: train2017 is split 90/10 into train/dev by a hash of the image ID (sha1, the last 2 hex digits mod 10 equal to 0 means dev); val2017 is test.
- Check the image counts (118,287 train2017 / 5,000 val2017) before anything else.

**Class pairs (fixed now):** old ∈ base, new ∈ first increment.
- Audio: cosine similarity of class-average log-mel spectra (128 mel, BEATs fbank settings), computed on train stems only. Overlapping pairs are those above the 75th percentile of all base×inc1 pairs; separable pairs are those below the 25th.
- Vision: mask co-occurrence on COCO train (our train split). For each base×inc1 pair, the fraction of images containing both classes in which their masks overlap or touch (dilation 3 px). Overlapping pairs are above the 75th percentile, separable below the 25th.
- Write `pairs.json` with the scores and the quartile thresholds.

## B. Controlled compositions (part B, after part A is reviewed)
- **Audio factorial renders** exactly as in §4.3: 40 dev + 40 test families per selected pair, four members (o, n) ∈ {0,1}², with a shared background (fixed RMS −30 dBFS), an o-stem onset uniform in [1, 4] s capped at 4 s, an n-stem covering the o-event from 0.5–1.0 s before to 0.5–1.0 s after, an ECR uniform in [−10, +10] dB, one common peak scale and 50 ms raised-cosine fades. Each render is 10 s long. Record the isolated energy of every component in every BEATs patch footprint (16 frames × 16 mel bins, flattened t*8+f).
- **Stationary new class** (for overhang renders): an inc1 class whose median frame-RMS coefficient of variation over its train stems is at or below the median across the inc1 classes. Overhang renders: 30 families per stationary class, as in §4.3.
- **Vision composites** as in §4.3: a new-class (inc1) instance pasted with its mask (3 px feather) onto an image containing an old (base) instance, coverage 5–40%, occlusion bins 0% / 1–30% / 30–60%, plus old-absent composites. Per 16×16 patch at 224 resolution (resize shorter side to 224 and center-crop; record the exact transform): visible old pixels, a boundary/interior label (residual old evidence above 10% of the patch area) and the O-orc owner (pasted mask above 50% of the patch).
- Donor and target come from the same split; source IDs (clip, uploader or image ID) are recorded for both roles, for the grouped bootstrap.
- Every family has a deterministic seed derived from (pair, split, family index).

## Criteria
- Sanity / identity fixtures (part B): the (0,0) member equals the background alone; the (1,1) member minus the (0,1) member equals the gained o-stem (≤1e-6); patch energies sum to the total energy; for vision, recomputing a composite from its recorded parameters is bitwise identical; each patch has exactly one O-orc label.
- Stop / report: any source-disjointness overlap, fewer than 50 eligible audio classes, missing COCO images, or a pool too small for 40+40 families in some selected pair (report the pairs; do not relax the rules).

## Implementation contract
- Allowed files: `src/cow/data/**` (new), `tests/test_data.py`, `experiments/E01_compositions/**`. Do not edit other `src/cow/` files: the E02 fixes are in progress there.
- CPU only. Use at most 16 processes (shared machine).
- Commands: `uv run --env-file .env python experiments/E01_compositions/build.py --part {A,B} [--smoke]`; `uv run --env-file .env pytest -q tests/test_data.py`.
- Artifacts: `experiments/E01_compositions/{streams.json,splits_summary.md,pairs.json,stats.md}`; part B adds manifests (CSV) plus renders and composites under `$N9_DATA/derived/E01/`.

## Amendment (2026-12-11, research lead: "source reuse across families")
- The spec does **not** require distinct stems per family: families may reuse sources.
- Each family within a pair+split must be a distinct (o-source, n-source) combination (audio: background drawn balanced too). Sources are drawn by balanced round-robin over a seeded shuffle of each pool, so per-role usage counts differ by at most 1.
- A pair+split is skipped only if the number of distinct possible combinations < the number of families required, or a pool is empty.
- Applies to audio factorial, overhang and vision composites (donor/host pools). Source-ID disjointness across splits is unchanged.
- Record per pair+split the number of distinct sources per role (bootstrap groups) and the max reuse count (in `partb_stats.json` and `stats.md`).
