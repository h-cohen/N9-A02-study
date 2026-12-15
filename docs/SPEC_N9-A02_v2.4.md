# N9-A02 · Copy-on-write token states: theory-guided continual learning on compositional inputs

> **Status (2026-12-14, v2.4.1 ADOPTED; architecture frozen).** v2.3 stays frozen for every test it defines. v2.4 (§R) and v2.4.1 (§S) add an E03 evidence freeze, the gate sequence G0–G5, and one candidate arm (read selection, CoW-RS). **Authorized now:** finish E03, archive it, and run G0 (integrity audit). **G1 (packed inference) and G2 (headroom) are authorized only if G0 ends in row 1 or 2 of §S1.** G3 onward need a new instruction. Read Amendments v2.1 (§Z), v2.2 (§P), v2.3 (§Q), v2.4 (§R) and v2.4.1 (§S) at the end first; later amendments override earlier ones.
>
> **Run-sheet question:** *At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?*
>
> **Key overrides:**
> - CoW-F has its own Stage-2 rule and is trained fork/reuse-only (P1);
> - the exposure ceiling sets the history-test budgets (P2);
> - the CoW-FC score is corrected (P3).
>
> This file is a **standalone handoff**: every definition, rule, number and endpoint needed to implement and run it is here. It supersedes the N9-A03 specs. Selective Token Twinning (STT, N9-A03) is the two-phase special case of the method defined below. All lessons from the four external reviews of N9-A04/A03 are already built in. Background, not needed to implement: `ANGLES.md` §N9-A03/A02, `N9-A03_METHOD.md`, `program/LITERATURE.md` §N9.
>
> **Goal.** A **theory-motivated method paper for a top-tier ML venue, as broad as possible**. The theory makes predictions; the experiments test them in two modalities and over multi-phase streams.
>
> **Audience.** An implementation agent with no prior context. Implement exactly as written.
> - **DECISION POINT**: stop and report.
> - **VERIFY**: check against the primary source and record the result.
> - **PROOF TASK**: research-lead work; the agent only runs the matching fixture.
>
> Report every fixture, gate and pre-registered prediction, including failures. Interpretation belongs to the research lead.

---

## 0. Executive summary

**Problem.** Continual learners that avoid replay protect old outputs in one of two ways:
- **isolation**, e.g. a frozen backbone, an isolated tail, side networks, or one-way attention;
- **local updates**, e.g. LSL's support gates (Ben-Kish, Kumar, Glass & Giryes, arXiv:2610.02126), routing, or null-space projection.

Both give each input token **one history**: one hidden state that all phases read. Compositional inputs break that assumption. A sound clip superposes sources, and an image contains several objects, so the same patch can carry evidence an old phase relies on and content a new phase must adapt to. A single history then forces a trade-off at that patch, and attention spreads whichever choice is made.

**Method.** **Copy-on-write token states (CoW).**
- Each patch carries a short **version chain** through the network.
- When phase $p$ arrives, a learned input-level policy chooses, per patch, one of three actions:
  - **reuse**: phase $p$ reads the newest existing version, unadapted;
  - **fork**: add a phase-$p$ version and keep the old ones;
  - **claim**: replace the old versions, hiding the patch from older phases.
- Every phase reads exactly one version per position, the newest one at or before it.

**Theory.**

| Result | Statement | Status |
|---|---|---|
| T1 | **Exact snapshot retention**, through any depth and attention, for every past phase | Provable |
| T2 | **Cost grows with the number of forks, not with the number of phases** | Provable |
| T3 | **Optimal allocation under separability**: fork where $\min(\text{new need}, \alpha\cdot\text{old value})$ is largest; gating is the zero-fork special case | Provable given the assumption |
| T4 | **Bridge to null-space methods**: first-order fork value relative to GPM/O-LoRA-style single-history adaptation is the part of the new-task gradient inside the old readout's sensitive subspace | Provable to first order |
| T5 | **Asymmetry**: claims are limited by distinguishability and need calibration; forks never change old outputs, so they need none | Elementary |

**Experiments.** Each one tests a theoretical prediction:
1. exactness fixtures;
2. a per-patch exhaustive enumeration that tests whether copies are ever needed and whether the separable model holds;
3. selector comparisons that test T3's $\min$ rule against ambiguity and one-sided scores;
4. multi-phase streams in audio (FSD50K) and vision (COCO) that test T2's cost scaling and the accuracy–latency frontier against the strongest baselines.

---

## 1. Definitions

### 1.1 Setting

- **Model.** A pretrained transformer backbone with frozen weights $W_0$, $L$ blocks and patch tokens $j=1..n$ computed independently per patch before the first attention layer.
- **Phases** $p=1..P$, each with its own class set $\mathcal C_p$ and labelled data for $\mathcal C_p$ only. Old labels are absent in later phases, and **no data from earlier phases is stored**; the only exception is the optional calibration buffer of §3.5.
- **Phase-$p$ parameters:**
  - a LoRA adapter $\Delta_p$, rank 16 in all blocks, on attention projections and MLP;
  - one register token $r_p$;
  - per-class heads $H_p$;
  - an action policy $\pi_p$ (§3).
- **Per-version model.** A phase-$p$ version is processed by $M_p = W_0+\sum_{s\le p}\Delta_s$, with $\Delta_{s<p}$ frozen. **DECISION POINT** at freeze: the cumulative form (default, allows forward transfer) or the own-adapter-only form, $W_0+\Delta_p$.

### 1.2 Version maps and the read rule

Each position $k$ has a version set $V_k \subseteq \{1,\dots,P\}$.
- **Initially** $V_k=\{1\}$.
- **Phase $p$'s action** on position $k$, applied in phase order at inference:

| Action | Effect on $V_k$ | Meaning |
|---|---|---|
| **reuse** | unchanged | Phase $p$ reads the newest version below it, unadapted by $\Delta_p$ |
| **fork** | $V_k \cup \{p\}$ | Old phases keep reading their versions; phase $p$ gets its own |
| **claim** | $(V_k\setminus\{s<p\})\cup\{p\}$ | Older phases lose access to $k$ |

**Read rule.** Phase $r$ reads position $k$ at version $\rho_r(k)=\max\{s\in V_k: s\le r\}$. If no such $s$ exists, position $k$ is **invisible** to phase $r$.

**Versioned forward pass.** At each layer $\ell$ there is a state $h^{(s)}_{k,\ell}$ for every pair $(k,s)$ with $s\in V_k$, plus one register state per phase.
- **Queries.** The query from $(j,r)$, or from register $r_r$, attends to exactly one key/value per visible position $k$, namely $h^{(\rho_r(k))}_{k,\ell-1}$, plus registers $r_{s\le r}$. **No position is ever counted twice in one query.**
- **Weights.** The state $(j,r)$ is computed with $M_r$.
- **Positions.** Every state keeps its original position index and relative-position bias. Reordering must never change the bias.
- **Heads.** $H_r$ reads only phase-$r$ quantities: its register, or pooling over $\{h^{(\rho_r(k))}_{k,L}\}$ for visible $k$. For audio frame-level heads, pooling is per time column.

**Special cases** (each must be reproduced exactly by fixtures F2–F4, §5):
- all reuse everywhere: frozen phase-1 model, no adaptation;
- no forks, only claim/reuse: phase-causal routing (PCDR), i.e. gating with one-way attention;
- fork everywhere at every phase: full per-phase duplication ($P$ isolated forward passes);
- two phases, forks restricted to a budget: STT (N9-A03);
- fork-only: sparse adaptive copies on a fully protected base (SA-k).

### 1.3 Restricted snapshot

The deployed map $V(x)$ results from applying all phases' policies to $x$. Its restriction to phases $\le q$ is $V^{\le q}(x)$, with $V^{\le q}_k = V_k\cap\{1..q\}$. The restricted model $f_q(x; V^{\le q})$ is the versioned forward pass that uses only parameters of phases $\le q$ and only versions in $V^{\le q}$.

---

## 2. Theory (statements; proofs are PROOF TASKs with matching fixtures)

**T1 — Exact snapshot retention.** For every input $x$ and phase $q$, the deployed phase-$q$ outputs satisfy $z_q(x) = f_q(x; V^{\le q}(x))$. Consequently:
- **(a) Invariance.** For a fixed map, $z_q$ does not depend on any parameter of a phase $>q$, at any depth, attention included.
- **(b) Exact retention.** If no phase $>q$ claims on $x$ (only reuse or fork), $z_q(x)$ equals the output of the end-of-phase-$q$ model **exactly**.
- **(c) Source of change.** Changes to $z_q$ come only from routing decisions, i.e. claims, never from learning.

*Sketch.* Induction over layers. A state $(k,s)$ with $s\le q$ reads only states $(k',\rho_s(k'))$ with $\rho_s(k')\le s$. Those are computed with $M_{\le s}$. Forks and reuse do not alter $V^{\le q}$.

*Fixtures:* F1, F5 and F6.

**T2 — Cost accounting.**
- Per layer, the number of token states is $N(x)=\sum_k |V_k(x)| + P$, with $P$ registers.
  - Each fork adds 1.
  - A claim replaces all older versions at a position with a single new one, so it **never increases** the count.
- MLP cost is $\propto N(x)$.
- Attention cost is $\le N(x)\cdot(n+P)$, because each query reads at most one key per position.
- Full duplication has $N=Pn+P$. CoW has $N \le n + F(x) + P$, where $F(x)$ is the total number of forks on $x$.
- **Memory and latency therefore grow with forks, not with phases.** The exceptions are the $P$ registers and the input-level policies, whose cost $O(P\cdot n\cdot d_\pi)$ is small and must be measured.

*Fixture:* F8 (state counts and measured latency).

**T3 — Optimal allocation under separability (two phases; it extends per phase).**

Per patch $j$, define:
- $n_j$, the **new need**: the increase in new-task loss when $j$ is reused rather than adapted;
- $v_j$, the **old value**: the change in older phases' outputs when $j$ is hidden from them (claim vs. reuse). It is **label-free**, measured as the summed symmetric KL over old-class sigmoid outputs of the frozen older model.

**Assumption S (separability).** Per-patch effects add up:
$$L(a)=L_0+\textstyle\sum_j c_j(a_j),\qquad c_j(\text{reuse})=n_j,\ \ c_j(\text{claim})=\alpha v_j,\ \ c_j(\text{fork})=0,$$
where $\alpha$ converts old-output divergence into loss units (§3.4).

Then, under a budget of $F$ forks:
1. The optimal policy forks the $F$ patches with the largest score $s_j=\min(n_j,\alpha v_j)$. Every other patch is claimed if $n_j>\alpha v_j$ and reused otherwise. This follows from an exchange argument for a unit-cost knapsack.
2. **Gating is the $F=0$ case.** Its optimal router is "claim iff new need exceeds old value". This is a principled gate rule, in contrast with LSL's "claim iff the token lies in the new support".
3. The **value of versioning** is $G(F)=\sum_{\text{top }F}s_j$, which is nondecreasing and concave in $F$.
4. **Ownership ambiguity is the wrong criterion.** A patch can be maximally ambiguous with $\min(n_j,\alpha v_j)\approx0$, or clearly owned with a large $\min$.

**Conjecture C3′.** Under bounded pairwise interactions, greedy top-$F$ is near-optimal; a submodular-type bound is a PROOF TASK. Separability itself is **tested** in §6.2.

**T4 — Bridge to null-space (single-history) methods, first order.**

Consider instead an *in-place* single-history update $\delta_j$ to patch $j$'s shared state. Let $J_j=\partial z_{old}/\partial h_j$ and $g_j=\partial \ell_{new}/\partial h_j$.
- Keeping old outputs fixed to first order requires $J_j\delta_j=0$.
- The best first-order new-loss decrease per unit step is then $\|\Pi_{\mathrm{null}(J_j)}g_j\|$, against $\|g_j\|$ unconstrained.
- Fork value **relative to null-space methods** (GPM, O-LoRA style) is therefore governed by the **conflict** $c_j=\|\Pi_{\mathrm{row}(J_j)}g_j\|$: the part of the new task's desired change that lies in directions the old readout depends on.

**Prediction.** Fork benefit over a null-space baseline concentrates on high-conflict patches. *Tested in §6.4.*

**T5 — Asymmetry between claims and forks.**
- **Claims.** For the clip-level claim event $A$, with $P_{old}$ the routing-feature distribution of old-only inputs and $Q$ that of mixtures, $Q(A)\le P_{old}(A)+\mathrm{TV}(P_{old},Q)$. Claims that rarely fire on old-only inputs therefore cannot fire often on mixtures whose routing features look old. Claims are capped by distinguishability, and they need calibration on old-only data to bound old-output change. Calibration bounds **how often** claims fire, not the accuracy of what is learned.
- **Forks never change old outputs (T1b)**, so the fork policy needs **no old data and no calibration**. It is a pure cost decision.
- **Corollary.** The **fork-only** variant gives exact retention on every input, exemplar-free and without calibration. Claims are an optional extension that trades exactness for interference reduction on mixtures.

---

## 3. Method details

### 3.1 Policy (input-level, deployable without labels)

**Inputs.** For each phase $p\ge2$, $\pi_p$ is a 2-layer MLP (hidden 128) on **pre-branch features** only: the patch embedding plus the mean of its 3×3 patch neighbourhood, taken before the first adapted block.

**Outputs:** predicted $(\hat n_j,\hat v_j)$.

**Decision at inference:**
1. Compute $\hat s_j=\min(\hat n_j,\alpha\hat v_j)$.
2. Fork the top-$F_p$ patches by $\hat s_j$, where the budget $F_p$ is a deployment hyperparameter.
3. Claim the remaining patches with $\hat n_j>\alpha\hat v_j + \tau_p$; $\tau_p$ comes from the calibration of §3.5 when enabled, and is 0 otherwise.
4. Reuse the rest.

**Fork-only variant (CoW-F).** No claims, so $\tau_p=+\infty$.

**Access regime**, as stated in the paper: *current-phase supervised training, no stored old data, unlabeled inference*. Old ground truth is used only for held-out evaluation.

### 3.2 Training phase $p$ (adapter, heads, register, policy)

1. **Warm-up** (40% of phase-$p$ epochs). Train $\Delta_p$, $H_p$ and $r_p$ under **budget-matched random action sampling**, so that every policy encountered later is in distribution:
   1. sample a budget $F\in\{0,1,2,4,8,16\}$ forks, uniformly;
   2. choose $F$ patches uniformly among all patches;
   3. assign every other patch independently to claim or reuse, using its O-fit ownership score (§4.4) mixed 50/50 with a fair coin.
2. **Targets**, on a 20% subset of phase-$p$ training inputs:
   - $v_j$ by exact leave-one-out on the frozen older model, label-free.
   - $n_j$ by exact finite differences per 2×2 patch group, then split equally within the group.
   - First-order proxies for all patches:
     - $\tilde v_j$ from the gradient × input of old outputs with respect to $h_j$;
     - $\tilde n_j=g_j\cdot(h^{(p)}_j-h^{(\rho_{p-1})}_j)$ at layer $L/2$.
   - Report the correlation between exact and proxy targets.
3. **Fit $\pi_p$** on targets: exact where available, proxies elsewhere, flagged.
4. **Main training** (remaining 60%). Actions come from $\pi_p$ at the sampled budget, with 20% random-action exploration.
5. **Freeze** $\Delta_p$, $H_p$, $r_p$ and $\pi_p$.

**Losses.**
- New classes: BCE on $\mathcal C_p$ labels.
- Older heads: **none**, since their outputs are exact by T1 for any non-claimed patch.
- Phase 1 trains $\Delta_1$, $H_1$ and $r_1$ with BCE; it has no policy.

### 3.3 Inference

1. Compute the pre-branch features once.
2. Apply $\pi_2,\dots,\pi_P$ in phase order to build $V(x)$.
3. Run one versioned forward pass.
4. Apply all heads.

### 3.4 The conversion $\alpha$

$\alpha$ is chosen on dev from $\{0.25,0.5,1,2,4\}\times\alpha_0$, where $\alpha_0$ matches the medians of $\alpha v$ and $n$ on training targets. The selection criterion is the joint dev objective $J=\bar\ell^{\text{Brier}}_{old}+\bar\ell^{\text{Brier}}_{new}$, class-balanced. Report sensitivity across all five values.

### 3.5 Optional claim calibration (CoW-FC+cal)

Split-conformal threshold $\tau_p$ on the clip score $\max_j(\hat n_j-\alpha\hat v_j)$, computed on **old-only** calibration clips:
- **Population.** The calibration set must be exchangeable with **each protected phase's** old-only test population; per-phase guarantees need per-phase calibration sets.
- **Data cost.** A buffer of $m_q\ge\lceil 1/\varepsilon_q\rceil-1$ clips per phase (199 at $\varepsilon=0.5\%$). Report it as stored data in bytes and access.
- **Exemplar-free alternative.** No calibration; report old-only drift empirically.

Coverage is marginal. Report empirical claim rates with CIs per phase and class. Prior work for this component: conformal CL (Gao & Liu, ICML 2025) and conformal routing (Uddin et al. 2026).

---

## 4. Data, backbones, compositions

### 4.1 Backbones (frozen $W_0$)

| Modality | Default | VERIFY |
|---|---|---|
| Audio | BEATs iter3+ (AS2M) | Patch layout (expected 16×16 on 128-bin fbank, ≈62×8 tokens per 10 s); relative-position-bias type and indexing; any cross-token front end |
| Vision | ViT-B/16, ImageNet-21k (AugReg) — DECISION POINT: alternative DINOv2 ViT-B/14 | Position embedding type; no register tokens in the default |

If a front end mixes neighbouring patches, record it, and define "the input" for T1 as the front-end output.

### 4.2 Streams (fixed before any model score)

| ID | Stream | Phases |
|---|---|---|
| A-gen | FSD50K multi-label: 30 base classes, then 4 increments × 5 classes | 5 |
| A-fg | Fine-grained species over environmental backgrounds — **DECISION POINT**: include only if VERIFY finds a licensed, strongly labelled source with isolated calls | 2–3 |
| V-coco | COCO multi-label class-incremental B40-C10: 40 base classes, then 4 × 10 (VERIFY the standard split file) | 5 |

The two-phase experiments of §6 use base → first increment.

**Class pairs for controlled compositions** are fixed before modelling:
- audio: by the cosine similarity of class-average log-mel spectra, with overlapping pairs above the 75th percentile and separable pairs below the 25th;
- vision: by mask co-occurrence statistics in COCO train.

### 4.3 Controlled compositions

**Source-ID disjointness.** Stems, backgrounds and COCO images are split into train/dev/test **by source recording or image ID before** any pairing or seeding. Where IDs are missing, group by file-name stem and report the rule. Bootstrap resamples group by **both source roles** (original and donor).

**Audio factorial renders.** Per (old $o$, new $n$) pair, 40 dev and 40 test families. Each family contains:
- one background, normalized to a fixed RMS;
- an $o$ stem with onset uniform in [1, 4] s, capped at 4 s;
- an $n$ stem covering the $o$ event from 0.5–1.0 s before to 0.5–1.0 s after;
- a new-to-rest energy ratio (ECR) uniform in [−10, +10] dB.

All four members $(o,n)\in\{0,1\}^2$ are rendered with identical background, gains and positions. Each family uses **one common peak scale** and 50 ms raised-cosine fades. Record the isolated energy of every component inside every patch footprint.

**Audio overhang renders** (timing endpoint), for each stationary new class:
- 30 families with the old offset $t_o\in[4,5]$ s and the new onset at $t_o-2$ s;
- the new offset at $d\in\{-1,0,0.5,1,2,3\}$ s, using the same truncated stem with a 50 ms fade;
- every $d$ also rendered without $o$.

**Vision composites.** A new-class instance is pasted with its COCO mask (3-pixel feather) onto an image containing an old instance:
- coverage 5–40% of the image;
- old-instance occlusion binned at 0%, 1–30% and 30–60%;
- **old-absent composites**: the same instance pasted onto old-absent images.

Per patch, record the visible old pixels and label the patch **boundary** (residual old evidence above 10% of its area) or **interior**.

### 4.4 Ownership features (used for training-time sampling, controls and baselines)

| ID | Definition |
|---|---|
| O-orc | **Oracle.** Audio: new owns a patch if the isolated new energy exceeds all other energy in its footprint. Vision: if the pasted mask covers more than 50% of the patch. Evaluation and oracle runs only |
| O-fit | **LSL at layer 0.** Diagonal GMM, $K=16$, on phase-$p$ patch embeddings, against a generic negative GMM on unlabeled in-domain patches. Score $a_j=\sigma(\log p_+-\log p_-)$ |
| O-lm | **Audio log-max dominance** (Ma, Gonzalez & Brown, arXiv:1904.03006) from per-phase spectral GMMs. Audio ablation only |

---

## 5. Stage 0–1 — infrastructure, exactness fixtures and training-free diagnostics

### 5.1 Fixtures (all must pass before any training beyond phase 1)

| ID | Test | Pass |
|---|---|---|
| F0 | Determinism; restricted attention with everything visible equals the unrestricted model; masked positions are never read (perturbing them leaves outputs unchanged) | ≤1e-6; exactly 0 |
| F1 | **T1 identity.** Deployed $z_q(x)$ equals the separately implemented $f_q(x;V^{\le q}(x))$, for random maps over 5 phases | ≤1e-5 |
| F2 | **All-reuse** equals the frozen phase-1 model | ≤1e-6 |
| F3 | **Fork-everywhere** equals $P$ separate full forward passes | ≤1e-5 |
| F4 | **No forks** equals an independent PCDR owner-mask implementation | ≤1e-5 |
| F5 | **T1a invariance.** Fixed map, randomize all $\Delta_{s>q}$ ten times | Old logits identical (≤1e-6; bitwise under deterministic kernels, reported separately) |
| F6 | **T1b.** On maps with no claims by phases $>q$, $z_q$ equals the end-of-phase-$q$ checkpoint, across a 5-phase random stream | ≤1e-6 |
| F7 | **Single key per position** for every query; relative-position bias unchanged under internal reordering | Exact |
| F8 | **T2 accounting.** Measured state count equals the formula; latency and memory are logged against $F$ and $P$ | Exact count |
| F9 | **Fork vs. reuse on old outputs.** Forking patch $j$ gives the same older-phase outputs as reusing it | ≤1e-6 |
| F10 | **Register bypass audit.** With no fork or claim by phase $p$, record what $H_p$ can still adapt through $r_p$ | Recorded |

### 5.2 Training-free diagnostic D0: interference vs. evidence loss

This uses frozen phase-1 checkpoints only. Train them as follows, with 3 seeds per stream:
- frozen backbone plus phase-1 LoRA in all blocks;
- register $r_1$;
- per-class 2-layer heads (dim → 256 → 1);
- BCE, AdamW (learning rate 1e-4 for LoRA, 1e-3 for heads);
- 30 epochs for audio, 20 for vision; checkpoint selected on dev mAP.

A frozen-backbone + heads variant is trained as well.

**The four conditions.** For each composition $y$ with original $u$, take the visible set $M$ from O-fit claims on $y$ and replay it on both inputs. Compute losses $a$ ($u$, all patches), $b$ ($u$, $M$), $c$ ($y$, $M$) and $d$ ($y$, all patches), using class-balanced Brier on defined pools (§7.1).

**Report:**
- evidence loss $b-a$;
- composition interference $c-b$ (not forgetting);
- restriction cost $c-d$;
- interaction $(c-d)-(b-a)$;
- physical loss $d-a$.

Each is reported against overlap, for O-orc, O-fit and an equal-count random mask. **No gate**: this calibrates expectations for T5 and claims.

### 5.3 Training-free diagnostic D1: attention leakage (justifies one-way reads)

Apply a random phase-2 LoRA to O-fit-claimed patches, with norm set to a 10% mean relative block-output change, 5 draws. Compare old-logit changes under:
- (i) full attention, where old queries may read adapted states (LSL-like);
- (ii) the CoW read rule, which must give exactly 0.

Repeat later with the trained adapter (§6.5).

---

## 6. Stage 2 — two-phase tests of the theory (base → first increment, both modalities)

Phase 2 is trained per §3.2 (3 seeds). Every test below runs on held-out dev data.

**Margins.** $m_{old}$ and $m_{new}$ are the 95th percentile of $|\Delta\ell|$ from two sources:
- repeated deterministic evaluations;
- content-free (background-only) patch groups.

### 6.1 Exhaustive per-group enumeration (main figure; tests whether copies are ever needed)

**Sample.** 500 held-out 2×2 groups per modality, stratified by O-fit ownership tertile and, in vision, by boundary vs. interior. The sample is drawn before any model score.

**Enumeration.** Each patch in the group takes reuse, claim or fork, giving $3^4=81$ assignments, with the rest of the input fixed. Two surrounding routes:
- **R0** (primary): the policy without forks outside the group;
- **R8** (secondary): the policy's top-8 forks outside the group, never inside it.

Record the total number of forks for every condition.

**Matching.** An assignment set *matches* all-fork if one of its members is within $m_{old}$ on $\ell_{old}$ **and** within $m_{new}$ on $\ell_{new}$.
- **Copy-requiring** group: no zero-fork assignment (16 of them) matches all-fork.
- **One-copy sufficient**: some one-fork assignment (32 of them) matches all-fork.

**Report**, per modality with 95% CIs:
- (i) copy-requiring prevalence, both in the stratified sample and **deployment-weighted** using natural stratum frequencies;
- (ii) one-copy success rate among copy-requiring groups;
- (iii) the full $(\ell_{old},\ell_{new})$ clouds for representative groups.

**Pre-registered modality predictions** (opposite outcomes are reported as findings):
- audio: copy-requiring prevalence peaks at intermediate new-energy fractions;
- vision: it is higher at boundary than at interior patches.

### 6.2 Separability test (T3 assumption)

From the 81 assignments, fit the additive model $c_j(a_j)$ by least squares per group, and report:
- the **additivity residual**: the $R^2$ of the additive fit, and the fraction of groups with $R^2\ge0.9$;
- **predicted vs. measured fork benefit** per patch, where the prediction is $\min(n_j,\alpha v_j)$ from the exact targets.

**Prediction:** the median $R^2$ is at least 0.8 in at least one modality. A failure means T3's selector is only a heuristic in that modality, and the paper must say so.

### 6.3 Selector comparison at matched budget (T3 prediction)

At $F\in\{1,2,4,8,16\}$ forks per input, on 1,000 held-out inputs per modality, with identical data access for all policies:

| Policy | Fork score |
|---|---|
| random | uniform, matched in time-column or row coverage |
| ambiguity | O-fit score closest to 0.5 |
| old-value only | $\hat v_j$ |
| new-need only | $\hat n_j$ |
| **CoW** | $\min(\hat n_j,\alpha\hat v_j)$ |
| CoW-exact | $\min(n_j,\alpha v_j)$ from exact targets (privileged reference) |
| greedy oracle | label-aware greedy on the joint loss; on a 50-input subset with ≤12 candidate groups, all subsets are enumerated to measure greedy suboptimality |

**Endpoints:** the joint Brier loss $J$, old- and new-class AP on defined pools (§7.1), and the curve $G(F)$.

**Predictions:**
- CoW beats random, ambiguity and both one-sided scores, with paired CIs excluding 0 at $F\le4$;
- $G(F)$ is concave.

**Swap test** (selector frozen): at $F=4$ on 200 inputs, swap each forked patch with an unforked one at fixed cost. Report the fraction of swaps that improve $J$ and the ranking accuracy.

### 6.4 Null-space bridge (T4 prediction)

**Baseline B-NS.** A single-history in-place adapter whose phase-2 LoRA updates are projected onto the null space of phase-1 input activations per layer (GPM-style; VERIFY the projection against the GPM paper).

**Measurement.** Per patch, compute the conflict $c_j=\|\Pi_{\mathrm{row}(J_j)}g_j\|$ at layer $L/2$ and the last layer.

**Prediction:** CoW's improvement over B-NS, at matched new-class performance, concentrates on high-conflict patches. Expect a positive Spearman correlation between $c_j$ and the per-patch fork benefit measured against B-NS, with a CI excluding 0.

### 6.5 Leakage with the trained adapter; claims vs. forks (T5)

- **Repeat D1** with the trained $\Delta_2$, and report the practical size of attention leakage under full attention.
- **Fork-only vs. fork+claim.** Compare CoW-F with CoW-FC (no calibration, and with calibration when a buffer is enabled) on:
  - old-class AP on mixtures;
  - old-only drift;
  - empirical claim rates on old-only and mixture inputs against the T5 bound, with TV estimated from routing-feature histograms.

### 6.6 Decision after Stage 2 (pre-registered)

| Outcome | Decision |
|---|---|
| Copy-requiring groups exist above margin in at least one modality, **and** CoW beats random and ambiguity out of sample (§6.3) | Advance to Stage 3 (multi-phase method evaluation) |
| No copy-requiring groups found | Report prevalence CIs for the tested streams and margins. The paper becomes *single-history allocation suffices on these compositional benchmarks*, with T3's gate rule ("claim iff new need > old value") as the method, tested against LSL's support gate in Stage 3 at $F=0$ |
| Copy-requiring groups exist, but the cheap policy fails while CoW-exact succeeds | Selector learning is the open problem. Report, then proceed to Stage 3 with CoW-exact as an oracle line and the cheap policy as the method |

---

## 7. Stage 3 — multi-phase method evaluation (the paper's main results)

### 7.1 Endpoints (defined before any model is trained)

**Old-class retention**, for every past phase $q$ after each later phase:
- frame-level AP (audio) or image AP (vision) over **defined pools**:
  - positives: old-present inputs;
  - negatives: old-absent inputs;
  - each pool includes both real and composed inputs, reported separately;
- **exact-retention rate**: the fraction of old-only inputs whose phase-$q$ logits are bitwise identical to the end-of-phase-$q$ model.

**Real-composition old detection:**
- audio with strong timestamps: old-class frame AP on frames where a new-class event is active, plus matched frames where none is;
- clip-only labels: reported as "old-class tagging on co-labelled scenes";
- vision: old-class AP on COCO val images containing at least one later-phase class, against old-negative images that also contain one.

**Timing (audio, overhang renders).**
- False old-class seconds in $[t_o+0.32, t_o+3.32]$ s.
- Contrasts:
  - $A(d)$: the change in false old-class seconds as $d$ increases, with the old source present;
  - $C(d)$: the same on the new-only renders;
  - each computed for the end-of-phase-$q$ model ($T$) and the deployed model ($S$).
- Report $A_S-A_T$, $C_S-C_T$, and their difference.
- Also report pre-offset recall and misses.

**New-class acquisition:** mAP per phase.

**Standard metrics:** final average mAP over all seen classes, and average incremental mAP.

**Cost:**
- end-to-end latency, median and p95, at batch sizes 1 and 32, on fixed hardware and input length;
- peak memory, throughput and FLOPs;
- policy time alone;
- states per layer against $P$.

### 7.2 Methods (equal tuning budget: 8 configurations per method, same random-search procedure)

| ID | Method | Role |
|---|---|---|
| **CoW-F** | Fork-only, policy $\min(\hat n,\alpha\hat v)$, budgets $F\in\{2,4,8,16,32\}$ per phase | Method, exact and exemplar-free |
| **CoW-FC** | Fork + claim, without calibration | Method, interference reduction |
| CoW-FC+cal | With the per-phase calibration buffer (bytes reported) | Variant |
| Gate-T3 | $F=0$, claim iff $\hat n>\alpha\hat v$ | Theory-derived gating |
| LSL-0 | $F=0$, claim iff O-fit density ratio > 0 (LSL gate at the input) with one-way reads | Support gating |
| LSL-full | LSL ported as-is: per-matrix GMM gates, full attention, adapters added | Parent method |
| SA-k | Fork-only with random selection at matched forks | Allocation control |
| B-NS | GPM-style null-space single-history adapter | First-order-exact single history |
| O-LoRA | Orthogonal-subspace LoRA (VERIFY implementation) | Single history |
| IT-d | Isolated tail, depth $d\in\{2,4,8,\text{all}\}$, one per phase | Depth-budget isolation |
| LST-w | Ladder side-tuning per phase, width $d/8$, $d/4$, $d/2$ | Width-budget isolation |
| FZ | Frozen backbone + per-phase heads; + RanPAC analytic head | Exemplar-free bar |
| TDR | Task-Density Routing / Latent-LoRA style sample-level density routing | Density-routed experts |
| Replay | ER, 500-input buffer | Reference (uses old data) |
| Joint | All labels | Upper bound |

### 7.3 Pre-registered predictions and decision rules

| ID | Prediction | Test |
|---|---|---|
| H1 | Exact-retention rate = 1.0 for CoW-F on all inputs, and for CoW-FC on claim-free inputs, across all phases | Fixtures and §7.1 |
| H2 | **T2**: CoW states per layer and latency grow with realized forks, not with $P$. The slope of latency against $P$ at fixed forks is no more than 10% of IT-all's slope | Cost curves over 5 phases |
| H3 | **Frontier:** at matched p95 latency (≤1.3× the frozen backbone) and new-class mAP within $\delta_{new}=2$ points of the best method in that latency range, CoW improves real-composition old detection over Gate-T3, LSL-0, LSL-full, SA-k, B-NS, O-LoRA and the best LST and IT within that range, with paired CIs excluding 0 | Main table |
| H4 | **T3 gate:** at $F=0$, Gate-T3 is at least as good as LSL-0 on the joint objective | Ablation |
| H5 | **Generality:** H2–H3 hold in both modalities | Both streams |
| H6 | **T4:** CoW's advantage over B-NS grows with the measured conflict of the stream's class pairs | Per-transition regression |

**Paper-type mapping:**

| Outcome | Paper |
|---|---|
| H1–H3 and H5 hold | Method paper: *copy-on-write token states*, with T1–T5 |
| H3 fails, but H1, H2 and H4 hold | Method paper on theory-derived gating (Gate-T3) with an exactness guarantee; versioning reported as the measured upper envelope |
| Stage 2 found no copy-requiring groups | Characterization paper: *single-history allocation suffices*, with T3/T5 and the measured limits |

---

## 8. Statistics

- Paired comparisons on identical inputs and seeds; **3 seeds** for Stages 2–3; 2,000-sample bootstrap percentile CIs.
- Resampling units:
  - audio: source recording, grouped by both source roles in renders;
  - vision: COCO image ID, grouped likewise.
- Seed variation and class-order variation are reported separately. For the multi-phase streams, add **one second class order** per modality in Stage 3.
- **Discovery vs. confirmation:**
  - fit policies and warm-ups on train;
  - choose budgets, $\alpha$ and margins on dev;
  - freeze, then evaluate the test splits **once**.
- Operating points are chosen on dev only. No interpolation on test, and no test point outside its supported latency range.

## 9. Known risks: report, don't patch

- **Separability may fail.** Then T3 becomes a heuristic. §6.2 measures this.
- **Label-free old value is a fidelity measure.** It can protect old-model false positives. Report signed old-label benefit next to fidelity on source-present and source-absent inputs.
- **Policy targets are expensive.** Exact leave-one-out and finite differences are computed only on a 20% subset; proxy correlations are reported. All target-computation passes are charged to training cost.
- **Vision occlusion erases evidence.** Forks cannot recover pixels that are gone. This is why the boundary/interior split exists.
- **Backbone familiarity.** BEATs was pretrained on AudioSet, which shares FSD50K's ontology, so frozen heads may be strong on A-gen. If new-class acquisition shows little adapter benefit, report it and weigh A-fg (DECISION POINT).
- **Calibration needs old data.** CoW-FC+cal therefore is not exemplar-free; CoW-F is.
- **Router cost is linear in $P$.** It is small per patch but must be measured (F8, §7.1).

## 10. Order of work and compute

1. Environment, backbones, data and VERIFY items → `results/verify.md`.
2. Compositions and renders (§4.3), with composition-identity fixtures.
3. Versioned forward pass; fixtures F0–F10, all passing.
4. Phase-1 checkpoints (both variants, 3 seeds per stream); D0 and D1 (§5). **Report; stop for the research lead.**
5. Time one epoch of phase-2 CoW training and of IT-all, and project GPU-hours for Stages 2 and 3. **DECISION POINT** if the Stage-2 projection exceeds 5 GPU-days.
6. **Stage 2** (§6), both modalities. **Report; stop** for the §6.6 decision.
7. **Stage 3** (§7), only on instruction.

## 11. Decision points to fix at freeze (proposed defaults)

| Item | Proposed default |
|---|---|
| Per-version model | Cumulative $W_0+\sum_{s\le p}\Delta_s$ |
| Vision backbone | ViT-B/16 ImageNet-21k (AugReg); alternative DINOv2 ViT-B/14 |
| Fine-grained audio stream | Include only if VERIFY finds a licensed, strongly labelled source with isolated calls |
| Margins | $\delta_{new}=2$ mAP points; old-only tolerance 1 point; selector minimum effect 0.01 Brier |
| Latency budget | ≤ 1.3× the frozen backbone, p95, batch size 1 |
| Calibration buffer | Off by default (CoW-F is the primary method); on only for CoW-FC+cal |

## 12. Provenance and positioning (for the paper; not needed to implement)

**Builds on:** LSL (support-local updates; the per-matrix theory and the "overlap → new phase" policy that this work generalizes).

**Closest prior, by component:**

| Component | Closest prior |
|---|---|
| One-way attention | Sandler et al., CVPR 2022; MixFormer; Progressive Nets |
| Token routing in continual learning | LLaVA-DyMoE; MH-MoE; Expert Choice Routing |
| Null-space single history | GPM; O-LoRA |
| Width / depth isolation | Side-tuning; LST; isolated tails |
| Patch masks and pruning | Vision DiffMask; DynamicViT |
| Dominance posteriors | Ma et al. 2019 |
| Conformal components | Gao & Liu 2025; Uddin et al. 2026 |

**Claimed novelty** (not found in searches to date; full-combination priority unverified):
- versioned per-patch states with a copy-on-write read rule;
- exact whole-network snapshot retention for every past phase, with cost scaling in forks;
- the separable allocation theory that yields both the fork policy and a gate rule;
- the first-order bridge to null-space methods;
- tests in two compositional modalities over multi-phase streams.

---

## Amendment v2.1 (2026-12-10): freeze review. Overrides v2.0 where they conflict. Method frozen after this amendment

Review: `program/source_documents/N9-A02_freeze_review_2026-12-10.md`. Every item below overrides the section it names.

### Z0. Headline and scope (overrides §0 framing)

**Headline:** *Copy-on-Write Token States for Continual Transformers.*

Each phase:
- reads earlier representations through a chronological read rule;
- allocates extra patch states only where adapting them benefits the current task.

A **fork** preserves every earlier read path, given that the earlier policies, budgets and preprocessing are fixed. A **claim** gives up that guarantee in exchange for the ability to change the old view.

**Scope conditions**, stated in the paper:
- a stable tokenization, with patch embeddings computed per patch before routing;
- directional (one-way) reads;
- frozen previous components: weights, registers, heads, policies and budgets.

Compositional inputs (audio superposition, visual occlusion) are where the claim variant matters. The fork-only method is general to transformers that meet these conditions.

### Z1. One decision principle with regime-specific policies (replaces T3's policy statement, §3.1 and §3.2 targets)

Let $C_R$, $C_C$ and $C_F$ be one patch's predicted costs under reuse, claim and fork, with the other routes fixed. The **value of a fork** is the cost of the best **permitted** non-fork action minus $C_F$.

**Policy.** Under additive costs and a unit cost per fork:
- fork the patches with the largest **positive** values, up to the budget;
- **never fill the budget with non-positive values**, because finite-difference targets can be negative;
- every non-forked patch takes its cheapest permitted action.

| Regime | Permitted alternative to a fork | Fork value (ideal costs) | Other patches |
|---|---|---|---|
| **CoW-F** (primary, exact retention) | Reuse | $n^{RF}_j = \ell_{new}(\text{reuse}) - \ell_{new}(\text{fork})$ | Reuse |
| **CoW-FC** (claims permitted) | The cheaper of reuse and claim | $\min(n^{RF}_j, \alpha v_j)$ | Claim if $\alpha v_j < n^{RC}_j$, else reuse |
| Claim disallowed for a patch at a calibrated operating point | Reuse | $n^{RF}_j$ | Reuse |

Under additive costs, $\ell_{new}(\text{reuse})-\ell_{new}(\text{claim})$ is written $n^{RC}_j$. It can differ from $n^{RF}_j$, because deleting old context changes the states that adaptive queries read. Both are measured on the **same surrounding route**.

**Counterexample motivating the split.** Take two patches with $(n,\alpha v)=(0.20,0.01)$ and $(0.05,0.05)$, and budget 1:
- the $\min$ rule forks the second patch;
- **with claims disabled**, that leaves a reuse cost of 0.20, whereas forking the first leaves 0.05;
- **with claims allowed**, forking the second and claiming the first costs 0.01, so the $\min$ rule is right there.

**Consequences.**
- **The primary CoW-F allocator needs no old-value estimate, no old-output KL and no $\alpha$.** Its target is $n^{RF}$, the new-loss difference between reuse and fork.
- **The CoW-FC surrogate needs an honest reading.** $\alpha v$ is a fidelity surrogate with a tunable scale. T3 proves optimality **for that surrogate** under Assumption S, and held-out true-label Brier and mAP test whether it is useful.
  - Default: $\alpha$ is fixed from **current-phase information only**, by median-matching $\alpha v$ to $n^{RC}$ on current-phase training targets.
  - Choosing $\alpha$ on old-labelled dev data is reported as a separate access regime.
- **Old value aggregation.** $v_j$ is the symmetric KL summed over prior heads' sigmoid outputs, **divided by the number of prior classes**, so the method does not grow more conservative just because more classes have been acquired. Fidelity targets are computed against the frozen end-of-phase-$(p-1)$ deployed model.
- **Proxy sign, corrected.** With $\Delta h_j=h^{adapt}_j-h^{reuse}_j$ and $g_j=\partial\ell_{new}/\partial h_j$ evaluated at the adapted state, $\tilde n^{RF}_j \approx -\,g_j\cdot\Delta h_j$. The v2.0 sign was wrong.
- **Direct targets.** On the enumeration subset, per-patch targets come from **matched assignments that differ in exactly one patch**. The v2.0 rule of dividing a 2×2 group target equally is a **group proxy**, labelled as such.

### Z2. Endpoints separated: exact preservation vs. selective claims (replaces §7.3 H3, adds to §7.1)

**Why the change.** On the same input and the same end-of-phase checkpoint, CoW-F and any other exact-retention method return **identical** old-head scores, mixtures included. CoW-F therefore cannot win on old-class detection at phase 1. In later phases acquisition histories differ, so report both the final old AP **and** the backward change from each method's own acquisition checkpoint.

**Primary result (CoW-F).** Two equivalent forms:
- **new-class acquisition at zero backward drift** under the pre-specified p95 latency cap;
- latency at matched acquisition and zero drift.

Comparators:
- the strongest **exact** baselines: isolated tail at each depth, LST at each width, SA-k (sparse path) with random placement;
- **new-need-only vs. random allocation**, at matched fork counts;
- a **register-only** model, with no forks;
- the original full-model baseline;
- logit-equality fixtures.

**Secondary result (CoW-FC).** At matched new acquisition and latency:
- improvement on old classes in **real mixtures**;
- an explicit tolerance for old-only degradation ($\delta_{eq}=1$ point);
- classwise gains and losses.

Beneficial drift is possible here, and it is reported as **drift**, not as preservation.

**Attribution rules.**
- If sparse adaptive copies with a learned selector beat only random placement, attribute the gain to **allocation**.
- If the real frontier does not improve, keep the mechanism result at its demonstrated scope.
- Gate-T3 (zero forks) claims inputs. It inherits historical equality **only** on inputs whose old visibility is unchanged.

**Pre-registered predictions (replace H3; H1, H2 and H4–H6 stand, as amended in Z4).**

| ID | Prediction |
|---|---|
| H3a | At the latency cap, CoW-F reaches new-class mAP at least that of the best exact baseline (IT-d, LST-w, SA-k with random placement) at zero drift. At matched mAP, its p95 latency is lower |
| H3b | CoW-FC improves old-class AP on real mixtures over CoW-F at matched new mAP and latency, with old-only degradation ≤ $\delta_{eq}$ |
| H3c | The new-need allocator beats random allocation at matched forks, with paired CIs excluding 0 |

### Z3. What the multi-phase generalization adds: intermediate-history ablation (new; Stage 3, run first among the multi-phase experiments)

**Setup.** Fork-only regime on the 5-phase streams, both modalities. For the current phase in phases 3–5, compare:
- **latest-available read**: the proposed rule, $\rho_p(k)$;
- **base fallback**: at positions the current phase reuses, it reads the **phase-1** version instead of an intermediate one.

All historical heads and their original reads stay unchanged.

**Matched across arms:** rank, fork budget, register convention, cumulative vs. own-adapter weight rule, training, data access. Report measured latency.

**Training.** Train one model per read convention; a convention swapped only at evaluation does not count.

**Report:**
- the **fraction of current-phase reads that use an intermediate version**;
- new-class acquisition, only for transitions with sufficient exposure: at least 5% of current reads intermediate, otherwise reported as uninformative.

**Prediction H7.** The latest-available read improves new-class acquisition over base fallback in both modalities, on transitions with sufficient exposure.

**Reading.** If intermediate reads are rare, the stream gives little evidence either way. A consistent gain in both audio and vision supports the broader architecture claim: keeping intermediate patch histories helps the next learner, beyond a frozen base plus independent sparse adaptations.

### Z4. Units corrected

**T2, restated.**
- The number of live patch states is $n+\sum_p(\text{forks}_p)$ minus versions removed by claims, plus one register per phase.
- Forking $F$ patches in each of $P-1$ increments without claims gives $n+(P-1)F$ states. **The count grows with phases when the per-phase fork budget is constant.**
- T2 is a bound on states and attention pairs. **Latency is empirical.**

**Budget convention**, declared per experiment:
- **(i) fixed new forks per phase**, the default, under which state count grows linearly in phases;
- **(ii) fixed total live versions**, which requires merging or eviction and is out of scope unless specified.

H2 is restated: at a fixed per-phase fork budget, the slope of CoW's state count and latency with phase is $F$ per phase, compared with $n$ per phase for isolated duplication. Report the ratio.

**Memory.** Parameters, activations and temporary workspaces are recorded separately.

**K/V projection rule (fixes an ambiguity).**
- Keys and values of state $(k,s)$ are computed **once, with the producing version's model $M_s$**, and read unchanged by every reader.
- The reader-specific alternative is an ablation only, with its extra cost reported.
- T1 holds under the producer rule, because a reader of phase $r$ reads only producers $s\le r$.

**Cumulative LoRA cost.** Measure merged per-version weight matrices against applying accumulated low-rank updates on the fly, and report both.

**T4, corrected.** Under its own assumptions (Euclidean unit step, freely chosen activation perturbation), the marginal first-order gain of a fork over the best in-place null-space step is
$$\|g_j\|-\|\Pi_{\mathrm{null}(J_j)}g_j\|.$$
The row-space norm summarizes the conflict but does **not** order this gain across patches.
- T4 is demoted to a **secondary, first-order proposition**.
- §6.4 now ranks patches by the corrected quantity.
- The comparison against GPM is an **empirical hypothesis**: GPM constrains parameter-gradient updates using stored activation subspaces, whereas $J_j$ lives in activation space.
- An **exact activation-space projection baseline** (B-AP) is added: the in-place update to $h_j$ is projected onto $\mathrm{null}(J_j)$. It tests T4 directly.

### Z5. Spec tightening

**Registers (overrides §1.2).** Each phase's queries read **only their own phase's register**, plus versions under the read rule. Earlier registers are not exposed. With this rule, fork-everywhere equals $P$ independent full passes.
- **F3** stands as written.
- **F2** (all-reuse) is restated: old outputs equal the frozen model's. The new register and head can still learn.
- **F10** records that bypass.

Use **numerical** equality (≤1e-5 or ≤1e-6, as listed) for the mathematical fixtures. Report bitwise equality rates separately under declared deterministic kernels.

**Old-head invariance wording.** The equality in T1 holds for a **preserved read graph**: frozen earlier routing functions, budgets, preprocessing and inference state, and an **input-level no-claim condition** for later phases. It does not hold for an individual unclaimed patch in isolation, because a claim anywhere on the input can change old predictions through lost context.

**What the 81 assignments test (overrides §6.2).** A high additive $R^2$ can coexist with wrong rankings under the policy, so $R^2$ is replaced as the criterion:
- **Primary: regret.** The extra joint loss of each policy's allocation against the **best enumerated allocation at the same budget**. It is computed on **independent groups**, with targets estimated without the group's own response table, and stratified by overlap and modality.
- Policies compared:
  - an unrestricted additive fit;
  - the exact-target heuristic, using one-patch-differing matched assignments;
  - the deployable predictor;
  - random;
  - ambiguity.
- $R^2$ is kept as secondary.
- Conclusions under R0/R8 are conditional on the surrounding routes. A failure to find copy-requiring groups is a **scoped** empirical result.

**Implementation defaults (new).**

| Item | Default |
|---|---|
| Phase-2+ epochs | Audio 20, vision 15 (40% warm-up / 60% main, as §3.2) |
| Adapter optimizer | AdamW, lr 1e-4, weight decay 1e-2, cosine schedule, 1-epoch warm-up |
| Policy optimizer | AdamW, lr 1e-3, 10 epochs on targets, MSE on standardized targets |
| Heads | AdamW, lr 1e-3 |
| Batch | 32 |
| Historical data per baseline | None for all, except Replay (500-input buffer) and CoW-FC+cal (calibration buffer, bytes reported) |
| Fidelity reference | Frozen end-of-phase-$(p-1)$ deployed model |

### Z6. Novelty statement (overrides §12 "claimed novelty")

Established precedents are kept prominent in the paper:
- task-specific transformer memory (Sandler et al. 2022);
- protected earlier computations (Progressive Nets; isolated tails; side networks);
- token-routing drift (LLaVA-DyMoE, CVPR 2026).

**Candidate contribution:** a **chronological read rule over sparse per-position versions**, together with a **decision policy derived from the actions permitted under the retention constraint**. It is evaluated by:
- five-phase exact preservation;
- acquisition per unit latency beyond the best exact baseline;
- positive value from reading intermediate histories (Z3) in both audio and vision.

The claim extension answers a separate question: correcting a detector's response to mixtures. Priority for the full combination remains unverified; the targeted copy-on-write / versioned-representation search is still owed.

### Z7. Updated order of work (replaces §10 items 6–7)

6. Stage 2 (§6, with Z1 targets and the Z5 regret criterion). Report; stop for the §6.6 decision.
7. Stage 3, on instruction, in this order:
   1. **Z3 intermediate-history ablation**;
   2. the CoW-F primary frontier (Z2, H3a and H3c);
   3. the CoW-FC secondary (H3b);
   4. the remaining baselines;
   5. a second class order.

---

## Amendment v2.2 (2026-12-10): pilot green-light corrections. Overrides v2.1 where they conflict. CoW-F architecture frozen; pilot approved

Review: `program/source_documents/N9-A02_pilot_review_2026-12-10.md`.

### P1. CoW-F gets its own Stage-2 rule; claims cannot veto it (overrides §6.6 for CoW-F, and §3.2 warm-up for CoW-F)

**Legal actions.** CoW-F's only zero-copy action is **reuse**, so the claim-based materiality test of §6.1 does not apply to it.

**Training.** The primary CoW-F model is trained in a **fork/reuse-only regime**, including warm-up:
- the warm-up samples a fork budget and fork positions as in §3.2;
- every other patch is **reused**;
- there are no claims anywhere in CoW-F training or evaluation.

CoW-FC is a separate model trained with claims, as in §3.2.

**Stage-2 test for CoW-F (from the same 2×2 enumeration).** Use only the $2^4=16$ reuse/fork assignments per group under route R0 (no forks outside the group). Report, per modality:
- **(i) the attainable gain curve:** the best new-task loss reduction against all-reuse at each fork count $k=0..4$ within the group;
- **(ii) the selector capture ratio at matched realized copy count:**
  - the cheap selector's gain, divided by the best attainable gain;
  - the same for random placement;
  - the difference between the two, with a paired CI;
- **(iii) at input level**, at $F\in\{1,2,4,8,16\}$: the new-class loss and mAP of the selector against random at matched realized forks.

**Stage-2 decision for CoW-F** (independent of the claim results):

| Outcome | Decision |
|---|---|
| Attainable gain at $k\ge1$ exceeds the margin $m_{new}$ in at least one modality, **and** the selector beats random at matched realized forks (paired CI excluding 0) | **Advance CoW-F to Stage 3** |
| Attainable gain ≤ margin in both modalities | Sparse forking has no headroom on these streams. Report; the research lead decides |
| Headroom exists but the selector does not beat random | Selector learning is the open problem. Advance with random placement as the allocator and the selector reported as negative |

The 81-assignment analysis and its decision rule (§6.1, §6.6, Z5) now apply **only to CoW-FC**. A negative CoW-FC result does not stop CoW-F.

### P2. Exposure ceiling for the intermediate-history test (amends Z3)

**Definition.** *Exposure* at phase $p$ is the share of the current phase's data-position reads that use an intermediate version, $2\le\rho_p(k)\le p-1$. It is computed on the **latest-read arm's** version map; the base-fallback arm has zero intermediate reads by design.

**Ceiling.** At most $(p-2)F$ positions can carry an intermediate version, so exposure $\le\min(1,(p-2)F/n)$. Repeated forks at the same position lower the ceiling further.

| $F$ per phase | Audio ($n\approx496$, VERIFY): $p=3$ | $p=4$ | $p=5$ | Vision ViT-B/16 @224 ($n=196$): $p=3$ | $p=4$ | $p=5$ |
|---|---|---|---|---|---|---|
| 2 | 0.4% | 0.8% | 1.2% | 1.0% | 2.0% | 3.1% |
| 4 | 0.8% | 1.6% | 2.4% | 2.0% | 4.1% | 6.1% |
| 8 | 1.6% | 3.2% | **4.8%** | 4.1% | 8.2% | 12.2% |
| 16 | 3.2% | 6.5% | 9.7% | 8.2% | 16.3% | 24.5% |
| 32 | 6.5% | 12.9% | 19.4% | 16.3% | 32.7% | 49.0% |
| 64 | 12.9% | 25.8% | 38.7% | 32.7% | 65.3% | 98.0% |

**Operating points.**
- **History test (H7)** at a budget whose ceiling is ≥ 10% by phase 4. Defaults:
  - audio $F=32$: ceiling 12.9% at $p=4$, 19.4% at $p=5$;
  - vision $F=16$: 16.3% at $p=4$, 24.5% at $p=5$.
- **Separately**, the latency-frontier runs keep low budgets ($F\in\{2,4,8,16\}$).
- **Recompute the table** with the verified token counts before training. **DECISION POINT** if the chosen history-test budget breaks the latency cap. The history test is a **mechanism test**: it reports latency but is not bound by the cap. The paper must report it as a separate operating point.
- **Exposure threshold.** H7 is evaluated only on transitions whose **realized** exposure is at least 5%. Report realized exposure next to the ceiling.

### P3. Corrected CoW-FC fork score (overrides the Z1 table row for CoW-FC)

Measure costs relative to fork, with the other routes fixed:
- $C_F=0$;
- $C_R=n^{RF}$;
- $C_C=(\ell_{new}(\text{claim})-\ell_{new}(\text{fork}))+\alpha v=n^{RF}-n^{RC}+\alpha v$.

The fork value is therefore
$$\min(C_R,C_C)-C_F=\min\!\left(n^{RF},\ n^{RF}-n^{RC}+\alpha v\right).$$
Non-forked patches are claimed if $\alpha v<n^{RC}$, and reused otherwise (unchanged). The v2.0/v2.1 short form $\min(n,\alpha v)$ is valid **only** when claim and fork have equal new-task loss, i.e. $n^{RC}=n^{RF}$.

The primary CoW-F score $n^{RF}$ is unchanged. The CoW-FC policy predicts three targets: $\hat n^{RF}$, $\hat n^{RC}$ and $\hat v$.

### P4. Wording fixes (amends Z4)

- $F$ is an **upper bound** on added patch states per increment. The allocator may leave budget unused, because it never forks a non-positive value. Report the **realized** forks per increment.
- The H2 latency slope is measured **in time per increment**, at a stated realized fork count.

### P5. Positioning (amends Z6)

**Prior work** chooses, per layer and per task, between reusing an older adapter module and adding a new one in a continual transformer (Zhang, Wang & Yang, ACL 2022, L204). Token-selection methods for efficient tuning also exist (lead, not yet identified; see L202 for token pruning).

**Lead contribution:** *a later phase can read **different historical versions at different positions of the same input**, while every earlier head keeps its original read path exactly*. Priority for this full combination is not established; the copy-on-write / versioned-representation search remains owed.

### P6. The paper's central result (pre-registered framing)

At a fixed p95 latency and **zero backward drift**, CoW-F acquires new classes better than the strongest exact baseline (H3a), **and** part of that advantage disappears when intermediate reads are replaced with base-only reads (H7), **in both audio and vision**.

- If both hold, the paper has direct evidence for a general architecture, for its efficiency, and for the mechanism behind its gain.
- No additional modality or theory section is added before the pilot.

### P7. Updated order of work (replaces Z7 item 6)

6. **Stage 2:**
   - CoW-F tests (P1), fork/reuse-only;
   - the CoW-FC tests (§6.1–6.5) as a separate track;
   - the P2 exposure table recomputed with the verified token counts.

   Report; **stop**. The research lead decides CoW-F advancement under P1 and CoW-FC advancement under §6.6 independently.

---

## Amendment v2.3 (2026-12-10): run-record clarifications after the Codex review. Overrides v2.2 where they conflict. Spec frozen for the pilot

Review: `program/source_documents/N9-A02_codex_review_2026-12-10.md`. No architecture change.

### Q0. Run-sheet question (put at the top of every run report)

> *At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?*

### Q1. Efficiency and mechanism results stay at their own operating points (amends P2 and P6)

**Two separate findings.**
- **Mechanism (H7-mech).** Latest-read vs. base-fallback at the history-test budgets (audio $F=32$, vision $F=16$). A positive result shows that intermediate histories *can* improve acquisition at that operating point.
- **Attribution at the frontier (H7-front).** Latest-read vs. base-fallback at the **same frontier configuration** that is compared in H3a, under the latency cap.
  - Run it only where realized exposure is at least 5% (see the P2 table; e.g. audio $F=16$ qualifies at $p\ge4$, vision $F=8$ at $p\ge4$).
  - If exposure there is below 5%, report H3a and H7-mech as **separate** findings. Do not claim that histories explain the at-cap advantage.

**P6 restated.** The central claim "part of the at-cap advantage disappears with base-only reads" requires **H7-front**. H7-mech alone supports "intermediate histories can help".

**Training schedule.** The history arms are trained with fork budgets sampled from $\{0,1,2,4,8,16,32\}$; this extends §3.2 to include 32. The frontier arms keep $\{0,\dots,16\}$.

### Q2. Exact random reference and absolute selector gain (amends P1 (ii))

**Random reference.** At each realized fork count $k$ within a 2×2 group, the random-placement reference is the **exact average loss over all $\binom4k$ assignments**, with no sampling.

**Primary Stage-2 selector statistic.**
- The **absolute** gain: random-reference loss minus selector loss, at $k=1,2,3$ only ($k=0$ and $k=4$ have a single choice).
- Paired 95% CIs over groups.

**Capture ratio.** The oracle capture ratio (selector gain ÷ attainable gain) is **descriptive only**, reported only where the attainable gain exceeds the margin $m_{new}$. Otherwise a near-zero denominator would inflate it.

### Q3. Architecture and selector are separate claims (amends P1's decision table and Z2)

| Comparison | What it establishes |
|---|---|
| CoW-F with **random** forks vs. the strongest exact baseline (IT-d, LST-w), new-class mAP at matched p95 latency and zero drift | **Architecture value**, earned even if the selector fails |
| Selector vs. random at matched realized forks (Q2 and input-level) | **Selector value** |
| CoW-F (best allocator) vs. isolated tails and side networks across the latency frontier | **Practical value** |

Each is reported as its own result; a failure of one does not erase another.

The P1 path "headroom exists but the selector does not beat random → advance with random placement" stands. In that case the Stage-3 headline is the architecture result, with random allocation.

### Q4. Status

The spec is **frozen for the pilot**. The remaining pre-run items are parameter freezes, not design:
- the §11 defaults;
- the verified token counts, to recompute the P2 table;
- the copy-on-write novelty search, which runs in parallel and does not block Stage 0–1.

---

## Amendment v2.4 (2026-12-14): post-E03 plan. Adds to v2.3; changes no v2.3 test, threshold or primary arm

Source: reviewer proposal `program/source_documents/N9-A02_v2.4_proposal_2026-12-14.md`, adopted with the modifications marked **(mod)**. Adjudication: `ANGLES.md`, N9-A02, "v2.4 proposal". Context: E03 (Stages 0–1) produced D0 (seed 0) and D1 (three seeds) and no phase-2 acquisition result, so no outcome that v2.4 could be fitted to has been observed.

### R0. Research question (restated, broader)

> *Can a later learner adapt fewer patches by reusing contextual states that earlier learners already compute on the current input, while every earlier score stays exactly unchanged?*

A gain at fixed fork count is **acquisition value**. Fewer realized forks at matched acquisition is **state saving**. Time or memory savings need their own measurement. There is no cross-example activation cache: a historical read reuses an earlier producer on the same input.

The v2.3 run-sheet question (Q0) still heads every report.

### R1. Freeze E03 before branching (blocking)

1. Archive code, docs, manifests, checkpoint and preprocessing hashes, per-example predictions, configs, seeds and results. Record the 50.7 GPU-h already spent separately. Mark superseded audio evaluations invalid. Tag the run reference immutably. Verify the mirrored BEATs checkpoint against an official digest when one exists.
2. **Split-access audit (blocking).** 6,080 audio inputs in D1 equals two renders of 3,040 dev families, so counts cannot settle test use. Export unique source, family, render, split and loader IDs per diagnostic, vision included, and check whether the 500-input exactness subset is shared with full attention. If any test composition informed design, every affected analysis is **exploratory**. Before calling a new split independent, check it for shared sources against everything used so far.
3. **D1 re-report.** On identical examples: intact old logits; restricted-map logits before and after the perturbation; fork-only logits. Report claim fractions, perturbation norms, old Brier/AP, per-class logit scales and sample counts, with one common baseline. With claims, fixed-map invariance and equality to the intact model are separate statements. Repeat with trained adapters.
4. **D0 re-report.** Raw a, b, c, d per seed and stratum. Add (i) random masks with the oracle count on each input and (ii) a translated or permuted contiguous control matched on coverage and valid support; keep the O-fit-count control. The location statistic is the paired, source-clustered difference c(random) − c(oracle) on the same inputs; evidence loss reported separately. Existing recovery ratios are descriptive. Oracle ownership is a privileged heuristic, not an optimum over masks.
5. **Three selectors, kept apart:** the GMM ownership baseline (the only one that has failed a test so far, in vision), the CoW-FC loss-based claim decision, and CoW-F's new-loss fork selector. O-fit is excluded from primary CoW-F routing. Audit whether O-fit's negative pool or repeated sample IDs expose older or future inputs, and state the stream-access regime of every baseline.

### R2. New candidate arm: CoW-F with read selection (CoW-RS)

**Unchanged:** latest-read CoW-F remains the primary arm, with all v2.3 tests.

**Action set.** At phase $p$ and position $j$, the available producers $H_j$ are those strictly before $p$, base included. Start with $H_j=\{\text{base},\ \text{latest distinct}\}$; a meaningful choice first exists at $p=3$. All intermediates are a later ablation. Current-phase queries store a **reader-specific** read index per reused position; a fork wins over any read. Each earlier reader keeps its own stored decision function. A position's producer is never overwritten globally.

**Targets.** On current-phase training data, holding surrounding actions, model, preprocessing, dropout and input fixed:
$$d_{js}=L_j(s)-L_j(\text{F}),\qquad s\in H_j,$$
with $L$ the mean BCE over observed current classes. Deployable policy: regress each $d_{js}$ on policy features $u$, **then** take
$$\hat s_j=\arg\min_s \hat d_{js}(u),\qquad \hat b_j=\min_s \hat d_{js}(u).$$
Fork the largest positive $\hat b_j$ up to the budget, otherwise read $\hat s_j$. Ties: phase 1, then earliest producer, then position index. With only the base available this is exactly the v2.3 CoW-F rule ($\hat b_j=\hat n^{RF}$).

Do **not** regress the per-example minimum: it uses labels to pick the read, and $\mathbb E[\min]\le\min\mathbb E$. Report label-aware (oracle) and deployable results separately, decode standardized predictions to common loss units before comparing, and check out-of-fold bias of the chosen action.

**Theory (lemma level, not a headline).** Under additive conditional costs and unit fork price: (a) top-positive-saving is optimal at a fixed budget (exchange argument); (b) adding a read option can only lower each position's residual saving, so at any fixed fork price the number of worthwhile forks cannot rise, and at a fixed budget the optimal loss cannot rise; (c) if predicted costs are uniformly within $\varepsilon$ of true assignment losses up to a shared constant, the predicted minimizer's regret is at most $2\varepsilon$. None of this guarantees lower latency, cheaper training, or gains from fitted selectors. Local enumeration tests local regret only; no global submodularity claim. Constructed separation example (one fork; base/history/fork losses A .30/.09/.08, B .18/.25/.10, C .20/.50/.19): base-only, fixed-latest and read-selection fork A, C and B, totals .46, .53, .39 (checked).

**Retention (T1) survives:** a query's producer is never later than its phase and every earlier reader's decision is a fixed function of inputs and earlier information. Add to F0–F10 and PAD: distinct readers choosing different producers at one position; forced-base and forced-latest equivalence; missing histories; policy perturbation; packed kernels.

**Implementation.** Existing patch and neighborhood features plus availability, producer age and frozen earlier selector scores; a shared small scorer with candidate metadata, **matched in feature access and capacity to the fixed-latest control**. One read decision per position per phase, shared across layers; gather by reader-specific indices; one register per phase; producer K/V. No candidate trajectories at deployment. Never old ground truth or test labels. A context-rich variant using an early frozen base block is allowed only after its scheduling cost is measured.

**Training.** Phase 2 has one earlier producer: train once. Phase 3: a common phase-2 checkpoint; a common warm-up with randomized base/latest reads on eligible positions and randomized fork/reuse; the v2.3 reference trained separately. Training-only paired target generation with fixed surrounding routes; 40/60 schedule; screen with at most four eligible and four base-only positions per input, then measure cost. Oversampled eligible positions need deployment weighting for aggregates. Marginal fork targets at a saturated budget use a common background with a free slot or equal-budget swaps. Include zero-fork and fixed-count controls; at fixed count force the same $k$ per policy as a diagnostic, and under the deployment rule allow unused budget.

**Three-phase local enumeration (dev).** Per 2×2 group, actions {base, intermediate when available, fork}: at most $3^4=81$ assignments, no claims. Report matched-budget regret for random, base, latest, a per-input global base/latest switch, and the per-position policy. Sample natural and eligible groups separately; do not infer deployment frequency from enriched samples.

### R3. Feasibility ladder before the full matrix (in order; stop and report after each)

**A. Engineering gate.** A five-phase packed skeleton with all heads, registers, preprocessing boundaries, policies, routing and realistic gathers. Zero forks, random and learned-like clustered masks at $F=4,8,16$ (audio 32 for the mechanism test only). Same-device elapsed time with warm-up, synchronization, interleaved reference blocks and contention logs; final numbers on an isolated device. Cap: batch-1 p95 ≤ 1.3× frozen (indicative 20.93 ms vision, 38.35 ms audio; recheck against a contemporaneous reference). If zero forks already misses the cap, profile the fixed cost before scaling. Time one phase-2 epoch, target generation and IT-all. Keep the 120 GPU-h Stage-2 projection decision point. Account for scorer, masks, gathers, parameter growth and routing dependencies (E02b): reuse adds no patch states but can cost wall-clock.

**B. Headroom, both modalities.** Keep the corrected phase-1 checkpoints; do **not** reselect phase-1 hyperparameters on the same dev results. On the actual phase-2 classes compare: pooled head on frozen phase-1 features; trained register with frozen projections; the same plus new LoRA at zero forks; random sparse forks; full private adaptation with the same register and LoRA. Same initialization, data, schedule, head and dev selection where comparable. Full adaptation is a headroom reference, not a guaranteed upper bound. If audio is flat, one predeclared pooled-readout LoRA vs. pooled-frozen pair is allowed. Audio is kept even if negative. Single seed = cost and failure screen only. **(mod)** Add an analytic closed-form head on frozen features (ALMA-style for audio, L3A-style for vision; L246–L247) as a reference point, so that "zero-fork + head" headroom is measured against the strongest cheap exemplar-free head.

**C. Phase-3 paired intervention (COCO first).** $F_2=16$, $F_3=8$. Clone a common prefix; precompute identical current fork indices. Report opportunity before routing, historical utilization after routing, and write overlap. Arms at identical current fork indices: latest read, phase-1 fallback, learned per-input global switch, learned per-position choice. Separately, the joint allocator may move forks. Same cumulative weights at initialization; one own-adapter repeat if positive. Same current-label access for all arms. Distinguish a frozen-model route swap from a retrained arm.
- **Exposure.** At 196 positions with 16 previous forks, at least 10 must survive the current forks to exceed 5%; with 8 current forks this is not guaranteed. **(mod)** Because the fork indices are precomputed, compute realized survivors on the common prefix **before** training and declare qualification then. If the pilot does not qualify, add a mechanism prefix with $F_2=32$ (≥ 24 survivors, ≥ 12%), labelled H7-mech-style.
- **Read-only diagnostic.** $F_3=0$ on a prefix with forks, compared against the same trained register reading only base. Mechanism only; never a substitute for H7-front. Audio: 32 prior forks at 496 valid positions gives at most 6.45%. Count valid positions per example and report padding.
- **Location test.** Per-position routing vs. a random permutation of the chosen base/history assignments among eligible positions, preserving per-input counts and current forks, averaged over fixed draws; plus the independently trained global switch. A gap to the shuffled route alone may be distribution shift. If one read strategy wins globally, use the simpler one.

**D. Confirmation, only after A–C.** The v2.3 five-phase, two-order, three-seed plan, its thresholds and H7-mech/H7-front, unchanged. Competitors: the strongest feasible exact competitor chosen on dev (trained protected task memories; appended patches with the same embeddings and projections; IT-d; LST-w), zero forks, original CoW-F; plus L3A/ALMA-style analytic heads **(mod: ALMA added)** under explicitly matched access, reported on the accuracy-vs-drift plane because they are not zero-drift. Mechanism comparisons match states; deployment comparisons tune independently at equal p95 caps and equal search allowance.

**Reporting.** Acquisition macro-AP over increments 2–5 per modality; historical transfer over eligible increments 3–5; all transitions including ineligible ones; final and incremental mAP; numerical and bitwise retention; latency; peak memory; parameter bytes; GPU-hours. Paired resampling of natural source IDs (or crossed source weights / independent source groups for reused compositions), seed-by-order effects shown separately. The history-eligibility subset is defined on the common latest reference **before** outcomes; report both use and availability; never select examples by whether the router chose history. Freeze schedules and primary comparisons on dev before opening any untouched test split.

**Secondary, new criterion (state saving).** At the phase-3 pilot: CoW-RS at $F=4$ vs. base-only $F=8$ and vs. latest $F=8$; success if the lower paired 95% bound of (CoW-RS − comparator) exceeds −0.5 mAP points, with realized mean forks and p95 reported. This margin is a new engineering criterion, independent of the frozen 2-point margin; "twofold saving" only if realized counts warrant it. At five phases include historical costs.

### R4. Decision table (after C; the research lead decides)

| Observation | Decision |
|---|---|
| Latest beats base; CoW-RS ties latest | Keep simple CoW-F; report CoW-RS as an ablation |
| CoW-RS beats both fixed reads and the global switch, with savings or accuracy at the cap | Lead with **selective reuse under exact retention**; confirm across orders and modalities |
| Label-aware choices strong, deployable choices fail | Check predictive features and held-out ranking once; do not expand the method on oracle results |
| No benefit from history; sparse replacement beats protected memory and appended patches | Pursue sparse adaptation; drop the historical-transfer explanation |
| Protected memory ties and transfer is absent at adequate exposure | Stop broad scaling: no demonstrated advantage over a simpler exact architecture |
| Vision succeeds, audio flat | Report heterogeneity; a vision-led claim needs further independent vision evidence |
| B shows no headroom in either modality | **Superseded by v2.4.1 §S3:** do not stop; run the cheap G3 historical-read diagnostic before deciding |

### R5. Deferred

The claims track (CoW-FC) is deferred. Both modalities are retained.

---

## Amendment v2.4.1 (2026-12-14): final review before the feasibility gates. Adds to v2.4; no architecture change

Review: `program/source_documents/N9-A02_v2.4_final_review_2026-12-14.md`. Verdict: freeze the architecture and gather evidence. All four recommendations adopted.

### S0. Gate sequence (names used in every report from now on)

| Gate | Question | Where specified | Authorization |
|---|---|---|---|
| **G0 Integrity** | Can we trust the evaluation? | R1, S1 | Now |
| **G1 Packed inference** | Does the architecture run within the latency budget? | R3-A (E02b) | After G0 row 1 or 2 |
| **G2 Adaptation headroom** | Is additional patch computation useful? | R3-B | After G0 row 1 or 2 |
| **G3 Historical transfer** | Can earlier computation improve later learning? | R3-C (route swap, read-only $F_3=0$, latest vs. base) | New instruction |
| **G4 Adaptive allocation** | Can historical reuse reduce added computation? | R2, R3-C (CoW-RS, state-saving test) | New instruction |
| **G5 Confirmation** | Does it generalize across modalities and orders? | R3-D, v2.3 | Only after G3–G4 evidence |

G3 and G4 hold the distinctive contribution. The full matrix (G5) waits for pilot evidence.

### S1. G0 is a publication-integrity gate

The audit separates *exposure* to test data from *contamination of later decisions*.

| Audit outcome | Required action |
|---|---|
| 1. D1 (and every other diagnostic) used dev data only | Proceed unchanged |
| 2. Test compositions touched, for diagnostics only | Disclose; classify affected results as exploratory; reserve independent confirmation data |
| 3. Test results influenced any method or design choice | Build a fresh confirmation split; **stop** for the research lead |
| 4. Test examples entered training, checkpoint selection or selector fitting | Rebuild affected artifacts and retrain; **stop** for the research lead |

**Source independence.** New compositions built from exposed source recordings are not automatically independent. Check source IDs across **every role**: old source, new source, background, donor, and overhang. Do this for every split, and for any replacement or confirmation split, before calling it independent.

### S2. Secondary analysis: audio separable vs. overlapping reversal

Separable pairs show more physical loss than overlapping ones (0.035 vs 0.016, seed 0). Analyse it on existing E03 predictions only; no new training. Run it after the three D0 seeds are in. It must not delay G1–G2.

Covariates:
- energy ratio and effective SNR;
- baseline old-class confidence on the isolated clip;
- duration and temporal overlap;
- spectral similarity vs. similarity in BEATs representations.

Analysis:
- a model with **old-class identity** as a fixed or random effect, so that a difference from intrinsically vulnerable old classes can show itself;
- grouped (source-clustered) CIs.

### S3. The phase-3 historical-read diagnostic is not gated on phase-2 acquisition

Phase 2 cannot test the value of intermediate histories. So a weak G2 result does **not** stop the cheap G3 diagnostic: COCO, a common phase-2 prefix with $F_2=16$ (or the $F_2=32$ mechanism prefix if exposure does not qualify), then:
- the frozen-model route swap (latest vs. base at identical current forks);
- the read-only $F_3=0$ diagnostic against a base-only register control.

Only G0 or G1 failure, or the research lead, stops G3. Trained CoW-RS arms (G4) still need their own instruction.

### S4. Specification files and IDs in the study repository

At the E03 commit, keep separately:
- `docs/SPEC_N9-A02_v2.3.md`: the original frozen pilot, unchanged in content;
- `docs/SPEC_N9-A02_v2.4.md`: this cumulative spec, v2.4.1, status ADOPTED;
- `experiments/E03_phase1_diag/report.md` (E03_REPORT): the evidence available before adoption;
- `docs/PROTOCOL_CHANGES.md`: each change, its motivation, its timing relative to the evidence, and who decided it.

**ID.** The method is **N9-A02** from 2026-12-14 on, matching the repository name and the research workspace. Documents written before that date keep the old label N9-A04 unchanged; `PROTOCOL_CHANGES.md` records the mapping. Run IDs, tags and file hashes are never rewritten. `docs/SPEC_N9-A04.md` becomes a pointer to the two new files.

---

## Change log

- **v2.0 (2026-12-10).** First version of N9-A02. Generalizes STT (N9-A03, spec v1.3) from two states to version chains over $P$ phases, with:
  - the theory T1–T5;
  - a theory-derived policy $\min(n,\alpha v)$ and gate rule;
  - fork-only exact and exemplar-free variants;
  - the 81-assignment enumeration with a separability test;
  - a null-space bridge test;
  - multi-phase streams.

  All design corrections from the N9-A04/A03 reviews are inherited:
  - AP pools;
  - margins and materiality defined against all single-history assignments;
  - budget-matched training and the swap test;
  - frozen selectors before scoring;
  - deployment-weighted prevalence;
  - TV limit on claims;
  - source-ID hygiene;
  - self-containment.
- **v2.1 (2026-12-10).** Amendment after the freeze review.
  - **Two errors corrected:**
    - the fork policy is now regime-specific; fork-only uses new need only, and a fork is taken only when its value is positive;
    - H3 is replaced, because CoW-F cannot beat other exact methods on old heads.
  - **Additions:**
    - intermediate-history ablation (Z3);
    - corrected T2 units and budget convention;
    - producer K/V rule;
    - corrected T4, with an activation-space baseline;
    - own-register rule;
    - regret-based separability test;
    - corrected proxy sign;
    - implementation defaults.
  - Method frozen.
- **v2.2 (2026-12-10).** Pilot green-light corrections.
  - CoW-F gets its own Stage-2 rule from the 16 reuse/fork assignments (attainable gain and selector capture) and is trained fork/reuse-only; claims cannot veto it.
  - Intermediate-read exposure ceiling $(p-2)F/n$, with a table; the history test uses audio $F=32$ and vision $F=16$.
  - Corrected CoW-FC score $\min(n^{RF}, n^{RF}-n^{RC}+\alpha v)$.
  - $F$ is an upper bound; latency slope per increment.
  - Positioning against adaptive compositional modules (ACL 2022).
  - Central result pre-registered (H3a + H7, both modalities).
- **v2.3 (2026-12-10).** Run-record clarifications from the Codex review:
  - H7 split into mechanism (history budget) and frontier attribution (same configuration as H3a);
  - fork budget 32 added to the history-arm training schedule;
  - exact random reference at each $k$ with absolute selector gain at $k=1..3$; capture ratio descriptive only;
  - architecture, selector and practical value reported as separate claims;
  - run-sheet question added.

  Spec frozen for the pilot.
- **v2.4 (2026-12-14).** Post-E03 plan, adopted from a reviewer proposal with modifications: E03 evidence freeze and a blocking split-access audit; D0/D1 re-reports; three selectors kept apart; new candidate arm CoW-RS (per-position choice among base and latest reads, then residual-value forking); lemma-level theory; feasibility ladder A–D; secondary state-saving criterion; ALMA/L3A analytic heads as references; exposure qualification declared before training, with an $F_2=32$ fallback; claims track deferred. No v2.3 test changed. Not launched.
- **v2.4.1 (2026-12-14).** Final review before the feasibility gates: gate names G0–G5 with authorizations; the integrity-audit outcome table and source-ID independence across roles; a secondary audio-reversal analysis adjusted for old-class identity; the cheap phase-3 historical-read diagnostic no longer gated on phase-2 acquisition; separate v2.3 / v2.4 spec files, a protocol-change log and the N9-A02 ID in the study repo. Architecture frozen. Authorized: E03 completion and G0; G1–G2 conditional on G0.
