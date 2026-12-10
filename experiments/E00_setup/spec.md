# E00_setup — environment, backbones, data, VERIFY items

## Decision and claim
- Decision this informs: whether the CoW read rule can be implemented on the default backbones as specified (per-patch tokens before the first attention layer, relative-position-bias indexing), and the verified token counts n that set the P2 exposure table and the history-test budgets (audio F=32, vision F=16).
- Hypothesis: BEATs iter3+ AS2M gives ~496 patch tokens per 10 s (16x16 patches on 128-bin fbank) with no cross-token front end; ViT-B/16 @224 gives n=196 with learned absolute position embeddings and no registers.
- Why smallest: no training; loads, inspects and downloads only.
- Project spec: `docs/SPEC_N9-A04.md` §4.1, §4.2, §10.1, P2, Q4.

## Data
- FSD50K (Zenodo, official dev/eval + vocabulary + ground truth) -> `$N9_DATA/fsd50k/`.
- COCO 2017 train/val images + instances annotations -> `$N9_DATA/coco/`.
- COCO B40-C10 class-incremental split: VERIFY the standard split file used by multi-label class-incremental work (the class order and the 40 base / 4x10 increments). Record source URL/commit and the exact class order.
- No preprocessing, splitting or pairing yet (that is E01).

## Method
- Backbones (frozen W0): BEATs iter3+ (AS2M) checkpoint; ViT-B/16 ImageNet-21k AugReg (timm `vit_base_patch16_224.augreg_in21k` or equivalent; record the exact tag).
- No DINOv2 (alternative is a DECISION POINT, not E00).

## VERIFY items -> `experiments/E00_setup/verify.md`
For each item: claim, primary source (paper section / file:line in official code / checkpoint key), result, and whether it matches the spec.
1. BEATs: patch layout (patch size, fbank bins, frame rate), exact token count n for a 10 s clip and for FSD50K's clip-length handling; positional encoding / relative-position-bias type and how it is indexed (does it depend on token order, can it be indexed by the original position under a reordering); any cross-token front end (conv/pooling that mixes neighbouring patches before the first attention). If one exists, define "the input" for T1 as the front-end output.
2. ViT-B/16: position embedding type, n=196 at 224, CLS token, no registers, pre-attention per-patch independence.
3. Both: forward through the backbone on a dummy input with deterministic kernels; record output shapes and whether two identical calls give bitwise-identical outputs.
4. Recompute the P2 exposure table (exposure ceiling min(1,(p-2)F/n), p=3,4,5, F in {2,4,8,16,32,64}) with the verified n, and state whether audio F=32 and vision F=16 still give a ceiling of at least 10% at p=4.
5. FSD50K: class count, that a 30-base + 4x5 stream (A-gen) is constructible (enough leaf classes with dev/eval clips); do NOT choose classes yet. Note licence constraints.
6. A-fg (spec §4.2): search only. Is there a licensed, strongly labelled source with isolated calls? Report candidates; do not download. (DECISION POINT for the user.)

## Settings
- Seeds: 0 for any determinism check.
- Compute: CPU or one idle GPU per AGENTS.md GPU policy. Downloads run detached (nohup), logs in `experiments/E00_setup/runs/<run_id>/`.

## Criteria
- Success: env installs with `uv sync`; both backbones load and forward; verify.md has every item with a source; downloads started (or finished) with checksums where the source provides them.
- Stop / report: any mismatch with the spec's assumptions (e.g. cross-token front end, absolute vs relative bias issue) or any DECISION POINT.

## Implementation contract
- Allowed files: `pyproject.toml`, `uv.lock`, `src/cow/` (backbone loaders only), `scripts/download_*.sh|py`, `tests/test_backbones.py`, `experiments/E00_setup/`.
- Commands: `uv sync`; `uv run --env-file .env pytest -q tests/test_backbones.py`; downloads via nohup.
- Expected artifacts: `experiments/E00_setup/verify.md`, the P2 table in it, download logs, `$N9_DATA/...` populated or in progress.
