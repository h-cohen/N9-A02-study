# E02_fixtures — versioned forward pass + exactness fixtures F0–F10

## Decision and claim
- Decision this informs: whether training beyond phase 1 may start (spec §5.1: all of F0–F10 must pass first), and whether the implementation realizes T1/T2 exactly on both backbones.
- Claim it can support / refute: T1 (exact snapshot retention, invariance), T2 (state accounting), special cases §1.2 (all-reuse, fork-everywhere, PCDR, fork-only).
- Why smallest: no data or training; random inputs, random LoRA/registers/heads, random version maps. Needs only the E00 backbones.
- Project spec: `docs/SPEC_N9-A04.md` §1.1–1.3, §2 T1/T2, §5.1, Z4 (K/V producer rule, cumulative-LoRA cost), Z5 (registers: own-phase only; numerical vs bitwise equality).
- Backbone facts: `experiments/E00_setup/verify.md` (line refs ≥135 in backbone.py are +2 now).

## Method (what to build)
Package `src/cow/`:
1. **Front end (shared, frozen, run once per input, original token layout).**
   - BEATs: fbank → patch_embedding → layer_norm → post_extract_proj → pos_conv residual → encoder layer_norm. Output = the T1 input, `[B, n, d]`.
   - ViT-B/16: patch_embed + absolute pos_embed[1:] (patch rows). **No CLS token** in the versioned pass (provisional decision, RESEARCH.md 2026-12-10). Phase registers replace it.
2. **Version map** `V`: per input, per position k, the set of versions (bool tensor `[B, n, P]`). Initially only version 1. Actions reuse / fork / claim per §1.2, applied in phase order. Read rule `rho_r(k) = max{s in V_k : s <= r}`, or invisible. Padding positions (BEATs) are invisible to everyone.
3. **Per-phase parameters**: LoRA `Delta_p` rank 16 on attention q, k, v, out projections and on MLP fc1, fc2 in all blocks. Register `r_p` (one token, d). Heads `H_p` = per-class 2-layer MLP (d → 256 → 1), reading the phase-p register (default) or mean-pooling over the phase-p read set (config). Per-version model `M_p = W0 + sum_{s<=p} Delta_s` (config `adapter_mode: cumulative` default, or `own`: `W0 + Delta_p`). **DECISION POINT at freeze (§11) — implement both behind the flag; do not choose.**
4. **Versioned forward pass.** At each layer there is one state per (k, s) with s in V_k, plus one register state per phase. Pack all states into one sequence of length N = sum_k |V_k| + P.
   - Every state (k, s) and register r_s is processed with M_s: q, k, v, out projection and MLP. **K/V producer rule (Z4):** keys and values of (k, s) are computed once with M_s and read unchanged by all readers.
   - The attention mask for a query of phase r (a state (j, r) or register r_r) allows exactly one key per visible position k, namely state (k, rho_r(k)), plus **only its own register r_r** (Z5). No position is counted twice.
   - Positions: every state keeps its original position index. BEATs relative bias plus GRU gate: compute the bias from original-index differences (do not rely on arange over the packed sequence). The gate uses the query state's own content, as upstream does. Pairs involving a register get bias 0 (provisional). ViT: positions are already in the front-end output; registers get no position embedding and are initialized from the pretrained `cls_token + pos_embed[0]`.
   - Layer norms, deep_norm residual scaling and MLP act per state. Batch the per-version projections by grouping states by s; dense masked attention is fine for this experiment.
   - Outputs: per phase r, the final register state, and the read set {h^(rho_r(k))_{k,L}} for pooling heads; logits z_r = H_r(...).
5. **Independent reference implementations, for the fixtures only, written separately from (4) and sharing no code beyond the backbone weights:**
   - `ref_full_pass(x, p)`: an ordinary single-history backbone forward with M_p, front end + register r_p, no versioning;
   - `ref_restricted(x, V, q)`: f_q(x; V^{<=q}), computed state by state (loop over layers, versions <= q, explicit read rule), using only phase-<=q parameters;
   - `ref_pcdr(x, owner, P)`: phase-causal owner-mask routing (each position owned by one phase; phase r reads positions owned by phases <= r; one history per position), coded directly from §1.2 "no forks".

## Fixtures (spec §5.1 tolerances; report max abs diff per fixture per backbone)
F0 determinism; all-visible restricted attention equals unrestricted (≤1e-6); perturbing masked or invisible positions leaves outputs exactly unchanged (diff exactly 0). F1 T1 identity: deployed z_q equals ref_restricted for random maps over P=5 (≤1e-5). F2 all-reuse: old outputs equal the frozen phase-1 model (ref_full_pass p=1) (≤1e-6). F3 fork-everywhere equals P separate ref_full_pass (≤1e-5). F4 no-forks equals ref_pcdr (≤1e-5). F5 fixed map, re-randomize all Delta_{s>q}, r_{s>q}, H_{s>q} ten times: old logits within 1e-6, plus the bitwise rate under deterministic kernels. F6 random 5-phase stream with no claims by phases > q: z_q equals the end-of-phase-q snapshot model (≤1e-6). F7 exactly one key per visible position per query (check the mask); the relative bias is unchanged under a random internal permutation of the packed states (exact). F8 measured N equals the formula n + forks − versions removed by claims + P; log latency p50/p95 at batch size 1 and memory (params / activations / workspace separately, Z4) against F ∈ {0,2,4,8,16,32} and P ∈ {2,3,5}, relative to the frozen backbone; also merged per-version weights vs on-the-fly LoRA (Z4). F9 forking patch j gives the same older-phase outputs as reusing it (≤1e-6). F10 with no fork or claim by phase p, record how much z_p still changes when Delta_p and r_p are re-randomized (register bypass; Recorded, no pass bar).
Run every fixture on both backbones, with random inputs (BEATs: random 10 s waveform; ViT: random 224 image), 3 random draws each, P=5 unless stated. For F1/F5/F6/F9 use random maps with mixed reuse/fork/claim at a moderate fork rate (~10% of positions per phase), including one draw where a claim makes some position invisible to phase 1.

## Settings
- Seeds: 0, 1, 2. Precision (amended after review round 1): equality fixtures run in **float64** as the pass/fail check at the spec tolerances (exact identities should then hold to about 1e-12); fp32 max diffs are reported alongside, for information. F8 latency in fp32 and bf16, both reported.
- Run the equality fixtures in both adapter modes (cumulative, own) and both head modes (register, pool).
- Determinism: strict flags as in tests/test_backbones.py. Bitwise rates reported separately (Z5).
- Compute: CPU for the equality fixtures if no GPU is idle. F8 latency only on a GPU that is idle for the whole measurement, with at least one other GPU left idle (AGENTS.md). Also fix the E00 GPU-test skip condition to require at least 2 idle GPUs.

## Criteria
- Success: F0–F9 pass at their tolerances on both backbones; F8 count exact; F10 recorded.
- Failure / stop: any fixture failing after one debugging pass. Report the fixture, the max diff and the suspected cause; do not relax tolerances. Stop on any ambiguity in the spec (report it rather than choosing).

## Implementation contract
- Allowed files: `src/cow/**` (do not edit the vendored `src/cow/beats/` beyond what is already documented; wrap or override instead), `tests/test_versioned.py`, `tests/test_fixtures.py`, `tests/test_backbones.py` (GPU-skip condition only), `experiments/E02_fixtures/**`.
- Commands: `uv run --env-file .env pytest -q`; `uv run --env-file .env python experiments/E02_fixtures/run.py [--smoke] --backbone {beats,vit} --fixtures all`.
- Expected artifacts: `experiments/E02_fixtures/runs/<run_id>/fixtures.json` (per fixture per backbone: pass, max diff, bitwise rate) and `F8_latency.csv`; one results.jsonl line per run_id.
