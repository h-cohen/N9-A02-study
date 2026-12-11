# E00_setup — VERIFY items 1–6

**Open decision points (user):** (1) A-fg source/licence (§6); (2) COCO B40-C10
class order — VOC-first (L3A) vs alphabetical (MULTI-LANE); (3) BEATs checkpoint
provenance — community HF mirror vs official OneDrive (see item 1). Also flagged:
BEATs has a cross-token front end (`pos_conv`), so "the input" for T1 = front-end
output (finding, not a decision — spec anticipates it).

Primary sources: BEATs official code (`microsoft/unilm`, `beats/`), BEATs paper
(arXiv:2212.09058), the BEATs iter3+ (AS2M) checkpoint config, and timm
(`vit_base_patch16_224.augreg_in21k`). Checkpoint loaded for verification is the
HF mirror `lpepino/beats_ckpts/BEATs_iter3_plus_AS2M.pt` (the official OneDrive
link returns HTTP 403 to non-interactive clients, so the community mirror is
used; see item 1).

---

## 1. BEATs: patch layout, token count, positional encoding, front end

**Claim (spec §4.1).** BEATs iter3+ (AS2M) yields ~496 patch tokens per 10 s
(16×16 patches on a 128-bin fbank), with a relative-position bias whose indexing
is reorder-safe, and "no cross-token front end".

**Primary source.** Vendored official code `src/cow/beats/` (from
`microsoft/unilm`, MIT): `BEATs.py`, `backbone.py`; checkpoint
`BEATs_iter3_plus_AS2M.pt` `cfg`.

**Result (measured + from checkpoint cfg).**
- Checkpoint `cfg`: `input_patch_size=16`, `embed_dim=512` (patch dim),
  `encoder_embed_dim=768`, `encoder_layers=12`, `encoder_attention_heads=12`,
  `encoder_ffn_embed_dim=3072`, `conv_pos=128`, `conv_pos_groups=16`,
  `relative_position_embedding=True`, `num_buckets=320`, `max_distance=800`,
  `gru_rel_pos=True`, `deep_norm=True`, `finetuned_model=False`
  (no AudioSet predictor → pure frozen feature extractor W0). n_params=90,311,792.
- Fbank: 128 bins, 16 kHz, 25 ms window / 10 ms hop (`BEATs.py:127`). A 10 s
  (160,000-sample) clip → **998 kaldi frames** → **62 time patches** ×
  **8 freq patches** = **n = 496** patch tokens (measured: `n=496`, output
  `[1, 496, 768]`).
- **Positional encoding = two mechanisms.**
  1. **`pos_conv` (convolutional positional embedding, cross-token front end).**
     `Conv1d(768→768, kernel_size=128, groups=16)` + `SamePad` + GELU
     (`backbone.py:33-46`), applied in `TransformerEncoder.extract_features` as a
     residual `x = x + pos_conv(x)` (`backbone.py:114-116`) **before** the
     transformer layer loop (`backbone.py:132`) — i.e. **before the first
     attention layer**. It mixes a 128-token window (16 time frames × 8 freq
     bins) of neighbouring patches, so patch tokens are **not** computed
     independently per patch. It sits inside the frozen `W0` encoder and is
     **not LoRA-adapted** (spec §1.1 LoRA wraps only attention projections + MLP).
  2. **Gated relative position bias (`relative_position_embedding=True`).**
     `relative_attention_bias = nn.Embedding(num_buckets=320, num_heads=12)`
     (`backbone.py:317`), **shared across all 12 layers** (`backbone.py:78-81`).
     Computed once in the first layer (`backbone.py:479-481`) via `compute_bias`
     (`backbone.py:419-430`): `relative_position = memory_position −
     context_position` (**token-index differences**, `backbone.py:420-422`),
     log-bucketed T5-style (`_relative_positions_bucket`, `backbone.py:392-417`;
     bidirectional → 160 buckets per sign, `max_exact=80`, log scale to
     `max_distance=800`), then added to the attention logits
     (`backbone.py:650-662`). With `gru_rel_pos=True`, the bias is scaled
     per-query by `gate_a_1 = gate_a·(gate_b·grep_a − 1) + 2`
     (`backbone.py:652-658`), where the gate comes from `grep_linear(query)` —
     a query-content gate (travels with the token, position-independent).
  No [CLS] token and no learned absolute position table.
- **Indexing / reorder-safety.** The bias depends only on the index *difference*
  `memory_position − context_position`, never on absolute positions. So under the
  CoW read rule (each state keeps its **original** position index), the bias can
  be computed from original index differences regardless of physical token order
  — reorder-safe **yes**. The `gru_rel_pos` gate is content-based, so it also
  survives reordering.

**Order before the first attention (corrected).**
`patch_embedding` (`BEATs.py:146`) → `layer_norm(512)` (`BEATs.py:149`) →
`post_extract_proj` (`BEATs.py:154-155`) → `dropout_input` (`BEATs.py:157`, eval
no-op) → `pos_conv` residual (`backbone.py:114-116`) → encoder `layer_norm`
(`backbone.py:119`) → `dropout` (`backbone.py:121`) → first attention
(`backbone.py:249`). **The input for T1 is the output of `backbone.py:119`**
(after the encoder `layer_norm`, before the dropout/first-attention). `pos_conv`
depends on the **physical token order**, so it is applied once per input on the
original (unreordered) layout; the versioned forward pass then starts from the
`backbone.py:119` output.

**Code that assumes a contiguous token sequence (order-sensitive).**
- `backbone.py:420-422` — `context_position`/`memory_position` are
  `torch.arange` position indices; `backbone.py:479-481` — `compute_bias` is
  called with sequence lengths and repeated per batch. Under the CoW read rule
  these must be replaced by **explicit** `position_bias` carried from the
  original position indices (the code already accepts a `position_bias` kwarg,
  `backbone.py:444,479`).
- `backbone.py:114-116` — `pos_conv` Conv1d over the flattened sequence.
- `BEATs.py:147-148` — flatten order: token index `= t*8 + f` (time-major × 8
  freq bins), i.e. the patch grid is flattened row-major from `[T, 8]`.
- `backbone.py:599-645` — `key_padding_mask` is asserted/expanded against
  `src_len` and applied per contiguous index (`backbone.py:633-645`).

**Matches spec?** Token count yes (496). **Relative-position bias present and
reorder-safe ✓** (the spec VERIFY explicitly asked for this — it is a gated
relative bias, not absolute). **"No cross-token front end" is FALSE**: the
`pos_conv` Conv1d is a cross-token front end, so "the input" for T1 is defined
above (output of `backbone.py:119`). `pos_conv` runs once per input on the
original layout; the relative bias (inside attention) is reorder-safe via
original index differences. **This is a spec-mismatch finding, not a blocker**
(spec anticipates it: "if one exists, define 'the input' for T1 as the front-end
output").

**Checkpoint provenance note.** Official checkpoint host is OneDrive (unilm
README, iter3+ AS2M row); OneDrive redirects to `onedrive.live.com` and returns
403 to non-interactive clients. Loaded file is the community mirror
`lpepino/beats_ckpts/BEATs_iter3_plus_AS2M.pt` (HF snapshot
`5b53b0404df452a3a607d7e67687227730e5bad1`); its `cfg` matches the BEATs paper
(12 layers, 768-dim, patch 16). If provenance must be official, the OneDrive file
needs a browser-based download.

---

## 2. ViT-B/16: position embedding, n=196, CLS, no registers

**Claim (spec §4.1).** ViT-B/16 @224 gives n=196 patch tokens with learned
absolute position embeddings and no registers.

**Primary source.** timm tag `vit_base_patch16_224.augreg_in21k` (ImageNet-21k
AugReg); `timm.models.vision_transformer.VisionTransformer`.

**Result (measured).** `forward_features` output `[1, 197, 768]` = 196 patches
(224/16 = 14×14) + 1 CLS. `cls_token` present; `pos_embed` learned absolute
`[1, 197, 768]`; `num_prefix_tokens=1`; no register tokens
(`registers`/`register_tokens` absent, 0). Pre-attention per-patch independence
holds: the patch stem is a `Conv2d` with stride 16 (non-overlapping), so each
patch is computed from a disjoint 16×16 image region before the first attention.

**Matches spec?** Yes. n=196, learned absolute position embeddings, CLS token,
no registers. Under the CoW read rule the absolute position index travels with
each token (keep original position index), which is the standard ViT case.

---

## 3. Both backbones: deterministic forward

**Claim.** Both load and forward on a dummy input with deterministic kernels;
record output shapes and whether two identical calls are bitwise-identical.

**Primary source.** `tests/test_backbones.py`; seeds 0; CPU (deterministic);
`torch.use_deterministic_algorithms(True)`.

**Result.**
| backbone | input | output shape | bitwise-identical (2 calls) |
|---|---|---|---|
| BEATs iter3+ AS2M | `[1, 160000]` wav (10 s) | `[1, 496, 768]` | **yes** (`torch.equal` True) |
| ViT-B/16 @224 | `[1, 3, 224, 224]` | `[1, 197, 768]` | **yes** (`torch.equal` True) |

**Matches spec?** Yes. Both load, forward, and are bitwise deterministic on CPU.

---

## 4. Recomputed P2 exposure table (ceiling = min(1, (p−2)·F / n))

Verified n: **audio 496**, **vision 196**.

| F per phase | Audio n=496: p=3 | p=4 | p=5 | Vision n=196: p=3 | p=4 | p=5 |
|---|---|---|---|---|---|---|
| 2 | 0.4% | 0.8% | 1.2% | 1.0% | 2.0% | 3.1% |
| 4 | 0.8% | 1.6% | 2.4% | 2.0% | 4.1% | 6.1% |
| 8 | 1.6% | 3.2% | 4.8% | 4.1% | 8.2% | 12.2% |
| 16 | 3.2% | 6.5% | 9.7% | 8.2% | 16.3% | 24.5% |
| 32 | 6.5% | 12.9% | 19.4% | 16.3% | 32.7% | 49.0% |
| 64 | 12.9% | 25.8% | 38.7% | 32.7% | 65.3% | 98.0% |

**P2 verdict.** Unchanged from the spec's §P2 table (spec already used n≈496 / 196,
now verified). The history-test budgets still clear the ≥10% ceiling at p=4:
- audio **F=32**: 12.9% at p=4, 19.4% at p=5 → **≥10% ✓**
- vision **F=16**: 16.3% at p=4, 24.5% at p=5 → **≥10% ✓**

No DECISION POINT: the chosen history-test budgets do not break the ≥10% ceiling.

---

## 5. FSD50K: class count, A-gen constructibility, licence

**Claim.** 200 classes; a 30-base + 4×5 (A-gen) stream is constructible; note
licence constraints.

**Primary source.** `FSD50K.ground_truth.zip` (Zenodo 4060432):
`vocabulary.csv` (200 rows, no header), `dev.csv` (40,966 clips), `eval.csv`
(10,231 clips); `FSD50K.doc/LICENSE-DATASET` + `README.md`.

**Result.** 200 leaf classes. Every class has dev+eval clips, so a 30-base + 4×5
stream (50 of 200 classes) is constructible (class selection deferred to E01 per
spec). **Licence:** FSD50K as a whole is **CC-BY 4.0** (`LICENSE-DATASET`);
individual clips are CC0/CC-BY/CC-BY-NC/CC Sampling+ (per-clip, in
`dev/eval_clips_info_FSD50K.json`). A subset of clips is **CC-BY-NC**, so
non-commercial reuse only; redistribution must preserve per-clip attribution.
(→ note for the paper and for any A-fg reuse.)

**Matches spec?** Yes.

---

## 5b. FSD50K clip length → token count

n = `beats_n_tokens(s)` = `(1 + (16000·s − 400)//160) // 16 * 8` (kaldi frame
count, then 16×16 patching). Measured for 10 s = 496 (matches forward).

| duration (s) | samples | kaldi frames | time patches (//16) | n (×8) |
|---|---|---|---|---|
| 0.3 | 4,800 | 28 | 1 | 8 |
| 4 | 64,000 | 398 | 24 | 192 |
| 8 | 128,000 | 798 | 49 | 392 |
| 10 | 160,000 | 998 | 62 | 496 |
| 16 | 256,000 | 1,598 | 99 | 792 |
| 30 | 480,000 | 2,998 | 187 | 1,496 |

The clip-duration distribution is measured in **E01** once the audio has
downloaded (E00 does not download/preprocess audio). Provisional rule (orchestrator,
to be confirmed at E01): **fixed 10 s inputs** — shorter clips zero-padded with the
padding mask, longer clips a random 10 s crop in training and non-overlapping 10 s
windows with max-pooled clip scores at eval — so **n = 496 always** at runtime.

---

## 6. A-fg: licensed, strongly labelled fine-grained species with isolated calls (search only)

**Claim (spec §4.2).** Include A-fg only if a licensed, strongly labelled source
with isolated calls exists.

**Result — candidates (no download).**
- **xeno-canto** (xeno-canto.org): ~1M recordings, fine-grained bird species
  (10k+ species), per-recording species + background-species metadata. Licence:
  per-recording Creative Commons (dominant CC-BY-NC-SA; some CC-BY). Not
  timestamp-strongly-labelled out of the box; "isolated calls" need curation.
- **BirdCLEF 2024** (Kaggle, derived from xeno-canto): ~190k clips, 3,476 species,
  clip-level strongly labelled (primary + secondary species). Licence
  CC-BY-NC-SA 4.0. Clip-level, not isolated-call timestamps.
- **BEAN benchmarks** (Cornell): CC-BY, timestamped bird-vocalisation annotations,
  but annotation-benchmark sized, not a large training set.
- **Watkins Marine Mammal Sound Database**: marine-mammal calls, CC-ish but small
  and marine (not "species over environmental background" in the bird sense).

**Verdict — ⚠️ DECISION POINT (user).** No single source cleanly satisfies
"licensed + strongly labelled + isolated calls" without curation, and the dominant
fine-grained-bioacoustics licence is **non-commercial** (CC-BY-NC / CC-BY-NC-SA).
The closest is xeno-canto (licensed, huge, fine-grained) + a curation step to
select isolated calls, or BirdCLEF 2024 (strongly labelled, but clip-level and
NC-licensed). **Do not proceed with A-fg until the research lead picks a source /
curation rule and confirms the licence is acceptable.**

---

## B40-C10 split (Data section VERIFY)

**Claim (spec Data).** The COCO multi-label class-incremental B40-C10 split =
40 base + 4×10 on COCO's 80 classes; record the source and exact class order.

**Result.** Both leading multi-label CIL implementations use base=40 / task=10 on
the 80 COCO classes, but they **disagree on class order**:
- **L3A** (ICCV 2025, `scut-zx/L3A`, commit `1067bbd`):
  `configs/l3a_tresnetm_coco.yaml` (`total_classes: 80, base_classes: 40,
  task_size: 10`); order hardcoded in `src/helper_functions/coco_loader.py:14-32`
  as `COCO_VOC_CATS + COCO_NONVOC_CATS` = the 20 VOC classes first, then the 60
  non-VOC classes **alphabetically**. Base = first 40 of that order.
- **MULTI-LANE** (CVPR 2025, `tdemin16/multi-lane`, commit `5ee982c`):
  `train_coco_40.sh` (`--base_classes 40 --num_tasks 5`);
  `continual_datasets/continual_datasets.py:728`
  (`self.category_names = sorted(list(self.categories.values()))`) = all 80 classes
  in **pure alphabetical** order.

Exact L3A base-40 order (VOC-first): airplane, bicycle, bird, boat, bottle, bus,
car, cat, chair, cow, dining table, dog, horse, motorcycle, person, potted plant,
sheep, couch, train, tv, apple, backpack, banana, baseball bat, baseball glove,
bear, bed, bench, book, bowl, broccoli, cake, carrot, cell phone, clock, cup,
donut, elephant, fire hydrant, fork; increments are the next 4×10 in the same
order (frisbee … microwave; mouse … sink; skateboard … tennis racket; tie … zebra).

**Verdict — ⚠️ DECISION POINT (user).** There is no single canonical "standard
split file": the VOC-first (L3A) and alphabetical (MULTI-LANE) orders give
different base-40 sets. The research lead must freeze one order before E01.

---

## Downloads (started, detached)

- FSD50K → `$N9_DATA/fsd50k/` (Zenodo 4060432; md5-verified per part).
- COCO 2017 → `$N9_DATA/coco/` (train2017 19.3 GB, val2017 0.8 GB,
  annotations_trainval2017 0.25 GB; no official checksums, size-checked).
- Logs: `experiments/E00_setup/runs/E00_setup_20261210-2122_download_{fsd50k,coco}/log.txt`.
- Status: launched detached (nohup), alive at +60 s (see report for PIDs/ETA).

---

## BEATs checkpoint provenance

**Official URL (primary source: `microsoft/unilm`, `beats/README.md`, table row
"Iter3+ | Tokenizer_iter3+ (AS2M) | BEATs_iter3+ (AS2M) | …", fetched raw with
`curl` on 2026-12-10):** `https://1drv.ms/u/s!AqeByhGUtINrgcpke6_lRSZEKD5j2Q?e=A3FpOf`
— hosted on OneDrive; the README lists **no** other channel (no GitHub release,
no HuggingFace/other mirror link anywhere in the file).

**Downloaded?** No — **the official link is not downloadable headless** (CPU-only,
no browser, no credentials). Probes:
- `1drv.ms` → 301 → `onedrive.live.com/:u:/g/personal/6B83B49411CA81A7/…`
  (`migratedtospo=true`) → **403**, body "The request is blocked" (bot filter).
- `onedrive.live.com/download?resid=6B83B49411CA81A7!25956&authkey=!AqeByhGU…`
  → 2 redirects → `login.live.com/login.srf` (anonymous access disabled →
  sign-in required).
- `api.onedrive.com/v1.0/shares/u!<b64(share url)>/root/content` → **401**
  `{"code":"unauthenticated" … UnauthenticatedVroomException}`.

**SHA256.**
| file | size (bytes) | sha256 |
|---|---|---|
| official (OneDrive) | — | **not obtainable** (403 / login required) |
| mirror `lpepino/beats_ckpts` @ `5b53b04`, `BEATs_iter3_plus_AS2M.pt` | 361,499,833 | `d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34` |

(The mirror hash equals the HF blob name, i.e. HF's own content hash of the file —
read-only blob, no local re-saving.) **Identical to official: unknown / not
determined** — no official bytes to compare. No claim of equality is made.

**Fingerprint recorded for a future comparison** (`torch.load`, `weights_only=False`):
`top_level_keys=["cfg","model"]`, 250 tensors, 90,354,032 parameters,
`state_dict_sha256` (sorted keys + dtype + shape + bytes) =
`50e61f0952b631a09033d3a7441d7f7cacf119d35e34af396c3f7e989c6dcc2a`,
`cfg_sha256` = `53029be05429c2e738aebcf1d6eeff9499f577353f162dbe523057b60813ce4b`
(cfg = 12 layers / 768 / patch 16 / relative_position_embedding, `gru_rel_pos`,
`deep_norm`, no predictor → pretrained, not fine-tuned). Script:
`/tmp/opencode/beats_fp.py` (one-line re-run against the official file yields the
verdict on tensor identity). Notes and probe log:
`$N9_ROOT/ckpt/beats_official/DOWNLOAD_BLOCKED.md` (directory ready, **empty of
weights**).

**Matches spec?** Partially. The behavioural claims in items 1–4 rest on the
mirror's cfg/state_dict, which are internally consistent with the BEATs paper and
the official cfg documented in the README/paper — but byte-level provenance of the
mirror is **unverified**. Closing this needs a browser-based OneDrive download
(interactive session) or an authenticated OneDrive/Graph token; that is the open
decision point (3) above.

> **Note (orchestrator, after review round 2):** the CoW-local edit at `src/cow/beats/backbone.py:135-137` shifted that file by +2 lines. Every `backbone.py` line reference at or after 135 in this file is 2 lower than the current code (e.g. first attention is `:251`). Reference: upstream microsoft/unilm@31c5b904.

---

## FSD50K extraction

**Claim.** The official FSD50K (Zenodo 4060432) dev + eval audio, vocabulary,
ground truth and metadata are on disk, byte-identical to the source, and the
counts match the dataset card (dev 40,966 / eval 10,231 clips, 200 classes).

**Primary source.** `https://zenodo.org/api/records/4060432` (record metadata,
`files[].checksum`), fetched 2026-12-10T23:48Z; `FSD50K.ground_truth/vocabulary.csv`;
`FSD50K.ground_truth/{dev,eval}.csv`; `FSD50K.doc/LICENSE-DATASET`.

**MD5 — all 11 downloaded files match the record** (`md5sum` vs `files[].checksum`):
`dev_audio.z01` faa7cf4c…, `.z02` 8f9b6615…, `.z03` 1196ef47…, `.z04` d088ac4e…,
`.z05` 81356521…, `dev_audio.zip` c480d119…; `eval_audio.z01` 3090670e…,
`eval_audio.zip` 6fa47636…; `ground_truth.zip` ca27382c…, `metadata.zip` b9ea0c82…,
`doc.zip` 3516162b…. No mismatch, nothing re-downloaded.

**Why extraction had failed.** Python `zipfile` cannot read Info-ZIP *split*
archives (`BadZipFile: zipfiles that span multiple disks are not supported`). The
`FSD50K.dev_audio.full.zip` left by the download run was a plain `cat` of the six
parts: it keeps the split markers (EOCD `disk=5`, `cddisk=5`) and per-disk
central-directory offsets, so it is not a valid single-file archive — Info-ZIP
`zip -T` rejects it too (`cannot update a split archive`). Fix: rebuild both full
archives with `zip -s 0 <base>.zip --out <base>.full.zip`, then `zip -T` them
(CRC of every member re-read) before extracting. No split part was modified or
removed.

**Result.** Extracted into `$N9_DATA/fsd50k/` (`/data/hadar/n9-cow/data/fsd50k/`):

| item | check | value |
|---|---|---|
| `FSD50K.dev_audio/` | `*.wav` count | **40,966** (expected 40,966) |
| `FSD50K.eval_audio/` | `*.wav` count | **10,231** (expected 10,231) |
| `FSD50K.ground_truth/vocabulary.csv` | data rows | **200** classes (index 0–199) |
| `FSD50K.ground_truth/dev.csv` / `eval.csv` | rows incl. header | 40,967 / 10,232 |
| zero-byte or unreadable wavs | `find -size 0`, `wave.open` spot-check | 0; spot-checks 44.1 kHz mono, 3.5–10.6 s |
| rebuilt `dev_audio.full.zip` / `eval_audio.full.zip` | `zip -T` | OK (18,413,167,867 / 6,258,939,299 B) |

Also extracted: `FSD50K.metadata/` (clip info JSON, collection vocab, pnp ratings),
`FSD50K.ground_truth/`, `FSD50K.doc/` (README + `LICENSE-DATASET`). Disk: 79 GB
total (46 GB archives kept + 24 GB dev audio + 8.3 GB eval audio + 34 MB metadata).
Run log: `experiments/E00_setup/runs/E00_setup_20261210-2350_extract_fsd50k/log.txt`.

**Licence.** `FSD50K.doc/LICENSE-DATASET:2-3`: "FSD50K as a whole is released
under … Attribution 4.0 International (CC BY 4.0)". Audio is Freesound-sourced;
per-clip licences are in `FSD50K.metadata/` (`pp_pnp_ratings_FSD50K.json`,
`collection/collection_{dev,eval}.csv`) — relevant to VERIFY item 5/6.

**Matches spec?** Yes: the §Data FSD50K line is satisfied (official dev + eval +
vocabulary + ground truth under `$N9_DATA/fsd50k/`), and VERIFY item 5's class
count (200) is confirmed from the shipped vocabulary. No class choice made.
