> **Q0 (verbatim, CLAUDE.md):** At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

# S1_stat_audit — dependence-aware uncertainty + phase-causal data-access audit

CPU only, dev data only, training-free. No test-split content or image/audio content was opened; only saved per-input records, E01 manifest CSV metadata and G0/E03/E03b/E02b reports were read. Full run: `S1_stat_audit_20261219-0340_full` (duration_sec 261.6, status ok; 2,000 bootstrap replicates, seed 0, coverage simulation 300 reps × 400 resamples). Smoke run: `S1_stat_audit_20261219-0345_smoke` (duration_sec 0.2, status ok). Outputs: `corrected_ci_table.csv`, `corrected_ci.json`, `conclusions_changed.json`, `runs/<run_id>/`; `data_access.md`; guard `validate_manifests.py`.

## 1. Existing bootstrap audit (what is resampled and what is ignored)

**Group key.** The old diagnostics resample `rec["group"]` = **`o_source|n_source`** for audio and **`host|donor_image`** for vision (`host` = `absent_image` for `old_absent`, else `target_image`): defined in `experiments/E03_phase1_diag/diag.py:252,256,275,276,292,300` and `experiments/E03b_rereports/diag_r.py:275,302`. D0 `_bootstrap`/`aggregate_seeds` (`src/cow/diag/d0.py:326-349,547-722`) and `_paired_location` (`d0.py:352-387`) resample these groups with replacement; D1 `aggregate_seeds` (`src/cow/diag/d1.py:536-608`) and D1r `aggregate_d1r_seeds` (`d1.py:675-916`) resample the same groups (D1r on the fixed 500-input subset); S2 `secondary/analysis.py:244-...` resamples the same D0 groups. `src/cow/diag/common.py:330-363` only loads dev families and assigns no source-role clustering; grouping is assigned in the callers above.

**What it accounts for.** Both D0 pairs of one audio family (`old`/`absent`, or D1 `11`/`01`) share a group and stay together. In vision, `occ0`/`occ1`/`occ2` rows of a family share `target|donor` and stay together. It resamples at the family-pair-of-sources level, 2,000 resamples, seed 0. Existing metric code recomputes class-balanced Brier inside each D0/Brier replicate from weighted sufficient statistics (`d0.py:531-544,606-645,668-722`), and recomputes Brier and macro AP inside each D1r replicate (`d1.py:611-668,828-909`): AP is recomputed inside each replicate (integer-weight AP expansion in the old code), not bootstrap-averaged from full-input predictions. E03 D1 `i_mean/i_max/ii_mean/ii_max` are means of per-input scalars (no AP/Brier statistic); S2 gap is the mean of precomputed per-pair additive Brier contributions (linear, recomputed inside the resample).

**Dependencies ignored.** (i) Source identity is not the group key: audio families sharing only `o_source` (up to 12 families/source), only `n_source` (up to 42), or only `bg_source` (up to 28) are treated independent; original recording and background identities are not clustered separately. (ii) Vision rows/families sharing only a host/target image, only a donor image, or an image ID reused across old/donor/background roles (untagged vs role-tagged graph below) are treated independent. (iii) Multiple renders/members/occlusion rows per source and shared examples across arms/diagnostics are not jointly clustered; D1r's 500 subset has the same defect. (iv) S2 resamples groups within the whole audio dev set but still ignores shared old/new/background sources across families and across separable/overlapping strata (the same old/new sources occur in both strata through different class pairs).

## 2. Dependence structure (E01 dev manifests + G0 ID tables + records)

**Audio dev (A-gen, 76 pairs × 40 families):** 3040 families = 6080 D0/D1 inputs; original `o_source|n_source` clusters = 3038.

| Role | Distinct sources | Families using role | Mean families/source | Max families/source |
|---|---:|---:|---:|---:|
| old_source | 1057 | 3040 | 2.8760643330179754 | 12 |
| new_source | 126 | 3040 | 24.126984126984127 | 42 |
| background | 181 | 3040 | 16.795580110497237 | 28 |

Family-source graph (audio, identity-merged = role-tagged since roles are disjoint): **1 component(s)**; largest component = **3040 / 3040 families (fraction 1.0)**, 1364 sources; singleton-family components = 0. **One giant component -> plain cluster resampling by one role or by connected components is invalid.**

**Vision dev (V-coco, 6,840 families):** 6840 families = 21703 D0/D1 composite rows; original `host|donor_image` clusters = 13574.

| Role | Distinct sources | Families using role | Mean families/source | Max families/source |
|---|---:|---:|---:|---:|
| old_target_host | 4538 | 6840 | 1.507271925958572 | 6 |
| donor_new_source | 2031 | 6840 | 3.3677991137370755 | 39 |
| background_absent_host | 5230 | 6840 | 1.3078393881453154 | 5 |

Family-source graph (vision): role-tagged — 177 components, largest **6602 / 6840 families (fraction 0.9652046783625731)**, 134 singleton components; identity-merged across roles — 9 components, largest **6832 / 6840 families (fraction 0.9988304093567252)**, 8 singleton-family components. **Giant component (96.5% role-tagged, 99.88% identity-merged) -> cluster-by-component and one-role clustering are invalid.**

## 3. Chosen method and justification

Because both modality graphs are single giant components (and independent source blocks would discard almost all dev data), I implemented a **multiway source-level bootstrap in pigeonhole / Bayesian-bootstrap weighting form** (`src/cow/stats/bootstrap.py`): each distinct source identity (recording/image ID) receives an independent Exp(1) factor weight per replicate (Dirichlet(1) weights over source levels; continuous analogue of independent multinomial resampling of each role's source pool); an observation's weight is the product over its **distinct** source IDs (audio: old, new, background; vision: host/target-or-absent image + donor image, with the same COCO image ID across roles sharing one weight). Weighted class-balanced Brier and weighted macro AP are recomputed inside every replicate from the weighted observations (`weighted_class_balanced_brier`, `weighted_macro_ap_from_pre`); 2,000 replicates, seed 0, independent source-level weights per analysis set. For a stratum CI, source levels are resampled among sources present in that stratum; for the S2 contrast, weights are drawn over all audio dev sources and applied to both strata, capturing cross-stratum source dependence. This is a defensible multiway/pigeonhole bootstrap (Owen 2007) for crossed source roles without requiring independent components; documented and unit-tested in `tests/test_stats.py`.

## 4. Synthetic coverage simulation

Full-grid synthetic data with known dependence: 225 families (old-grid × new-grid = 15×15), background levels 8 assigned round-robin; `y = a_old + b_new + c_bg + eps` with unit-variance source effects and `sigma_eps=0.5`, true mean = 0.0; old cluster bootstrap by the unique `(o,n)` group vs the new multiway source bootstrap; 300 repetitions, 400 bootstrap resamples, seed 0.

| Method | Nominal 95% coverage | Mean 95% CI width |
|---|---:|---:|
| Old one-way cluster bootstrap (`o|n` unique family) | 0.33666666666666667 | 0.44513538512801687 |
| New multiway source bootstrap | 0.92 | 1.873448154411576 |

The old method undercovers badly (coverage 0.33666666666666667) because shared sources are treated as independent; the multiway method approximately meets nominal 95% (coverage 0.92; 300 reps, seed 0; test in `tests/test_stats.py::test_synthetic_coverage_simulation_multiway_vs_old`).

## 5. Old-vs-corrected 95% CI table (all headline D0 / D0-location / D1 / D1r / S2 quantities; original CIs kept)

All rows below are copied from `corrected_ci_table.csv` (point estimates are unchanged; corrected CIs use the multiway bootstrap above). `changed?` flags a change in whether the 95% CI crosses 0. D0 rows include every mask (`orc`, `ofit`, `random`, `rand_oc`, `shape`) and every stratum; D0-location is `c(rand_oc) − c(orc)` on identical inputs; D1 E03 is full-dev `i_mean/i_max/ii_mean/ii_max`; D1r is the E03b 500-input subset; S2 is the audio separable-vs-overlapping gap.

| Category | Stream | Quantity | Mask | Stratum | n | Point | Original 95% CI | Corrected 95% CI | Zero-conclusion changed |
|---|---|---|---|---|---:|---:|---|---|---|
| D0 | audio | evidence_loss | orc | all | 6080 | 0.008619853716112255 | [0.006400051848787312, 0.010951033862195746] | [0.003993929341061682, 0.014283194701108276] | no |
| D0 | audio | interference | orc | all | 6080 | 0.009470100450149824 | [0.007204363303920622, 0.011829718454282387] | [0.004607531004665271, 0.015017041032823333] | no |
| D0 | audio | restriction_cost | orc | all | 6080 | -0.013588535092970774 | [-0.016423738376073565, -0.010991899325616596] | [-0.020293239019728692, -0.008129111796346044] | no |
| D0 | audio | physical_loss | orc | all | 6080 | 0.031678489259232855 | [0.027617073823825566, 0.03567824575743688] | [0.02317739223609476, 0.04106163606974241] | no |
| D0 | audio | evidence_loss | ofit | all | 6080 | 0.02067695759827874 | [0.015834211593544943, 0.025233748020563218] | [0.009471252856695561, 0.032166241505822576] | no |
| D0 | audio | interference | ofit | all | 6080 | 0.010396497821728615 | [0.007463184350420468, 0.01335094298417853] | [0.004154798672317637, 0.017622964419396755] | no |
| D0 | audio | restriction_cost | ofit | all | 6080 | -0.0006050338392254995 | [-0.004443912076481934, 0.0031607222034596306] | [-0.009630320860101975, 0.007934352798544002] | no |
| D0 | audio | physical_loss | ofit | all | 6080 | 0.031678489259232855 | [0.027617073823825566, 0.03567824575743688] | [0.02317739223609476, 0.04106163606974241] | no |
| D0 | audio | evidence_loss | random | all | 6080 | 0.00030982141082047665 | [-0.0028413500055067997, 0.003534499661941203] | [-0.006457455504989954, 0.007739667493420185] | no |
| D0 | audio | interference | random | all | 6080 | 0.027900888836060605 | [0.023847571981424818, 0.031658594652447476] | [0.019618314427123786, 0.03720236974160368] | no |
| D0 | audio | restriction_cost | random | all | 6080 | -0.0034677790123517718 | [-0.006000167328328584, -0.0008730403012453123] | [-0.00904614696483649, 0.002384949396416525] | YES |
| D0 | audio | physical_loss | random | all | 6080 | 0.031678489259232855 | [0.027617073823825566, 0.03567824575743688] | [0.02317739223609476, 0.04106163606974241] | no |
| D0 | audio | evidence_loss | rand_oc | all | 6080 | -0.00044342246571612193 | [-0.0012825627403929211, 0.0003881006307705071] | [-0.002265380408951651, 0.0013570840097109052] | no |
| D0 | audio | interference | rand_oc | all | 6080 | 0.031295921514076765 | [0.02736285883578972, 0.03524985762998271] | [0.02285485572604106, 0.040548211427524086] | no |
| D0 | audio | restriction_cost | rand_oc | all | 6080 | -0.0008259902108722073 | [-0.0013648813512598694, -0.00023788016525384866] | [-0.0021185246278576405, 0.0004366545074561553] | YES |
| D0 | audio | physical_loss | rand_oc | all | 6080 | 0.031678489259232855 | [0.027617073823825566, 0.03567824575743688] | [0.02317739223609476, 0.04106163606974241] | no |
| D0 | audio | evidence_loss | shape | all | 6080 | 0.008289653303891586 | [0.00615810982049412, 0.010517285550573017] | [0.003886652315874188, 0.013551155826635176] | no |
| D0 | audio | interference | shape | all | 6080 | 0.025136059345937805 | [0.021888276936746037, 0.02844786982565134] | [0.0187246462071135, 0.033196788653779584] | no |
| D0 | audio | restriction_cost | shape | all | 6080 | 0.001747223390596538 | [0.0004492662727178765, 0.0030818462120122225] | [-0.0009670430558462792, 0.005106528045327565] | YES |
| D0 | audio | physical_loss | shape | all | 6080 | 0.031678489259232855 | [0.027617073823825566, 0.03567824575743688] | [0.02317739223609476, 0.04106163606974241] | no |
| D0_location | audio | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | all | 6080 | 0.012762544882098567 | [0.010105978757601285, 0.015554462116806252] | [0.007345334285356584, 0.01944717364311572] | no |
| D0 | audio | evidence_loss | orc | overlapping | 3040 | 0.009254320469712677 | [0.006298794158763654, 0.012227589444368012] | [0.0038121603820616594, 0.016297286736069064] | no |
| D0 | audio | interference | orc | overlapping | 3040 | 0.002933907463277282 | [0.00034782905623488894, 0.005498610445176283] | [-0.0026679415945880455, 0.008971882148640297] | YES |
| D0 | audio | restriction_cost | orc | overlapping | 3040 | -0.0014450017191680968 | [-0.005343163911188521, 0.0025261923208327367] | [-0.009748418591772896, 0.007427168153513666] | no |
| D0 | audio | physical_loss | orc | overlapping | 3040 | 0.013633229652158055 | [0.008787115233174565, 0.018378078466352032] | [0.0032550275800664113, 0.025057229409777098] | no |
| D0 | audio | evidence_loss | ofit | overlapping | 3040 | 0.01938632504306013 | [0.012686034223570637, 0.026049124381897222] | [0.00404798742375866, 0.03419304216996497] | no |
| D0 | audio | interference | ofit | overlapping | 3040 | 0.008096621403489138 | [0.004615010506625986, 0.01176663150251096] | [0.0006531482498513671, 0.016770187784196186] | no |
| D0 | audio | restriction_cost | ofit | overlapping | 3040 | 0.013849716794391212 | [0.008368382374217808, 0.01979633380940431] | [0.0008403185743772666, 0.026290040065391405] | no |
| D0 | audio | physical_loss | ofit | overlapping | 3040 | 0.013633229652158055 | [0.008787115233174565, 0.018378078466352032] | [0.0032550275800664113, 0.025057229409777098] | no |
| D0 | audio | evidence_loss | random | overlapping | 3040 | 0.0032069945196136485 | [-0.0005036056626841205, 0.007030615932140968] | [-0.004123030750640737, 0.011122587002673106] | no |
| D0 | audio | interference | random | overlapping | 3040 | 0.0123018906801818 | [0.007857048696334386, 0.0169050757016193] | [0.002733616916335657, 0.022848051367047293] | no |
| D0 | audio | restriction_cost | random | overlapping | 3040 | 0.001875655547637393 | [-0.0019654724372517394, 0.006141197078803302] | [-0.006226294095580755, 0.010515430893230482] | no |
| D0 | audio | physical_loss | random | overlapping | 3040 | 0.013633229652158055 | [0.008787115233174565, 0.018378078466352032] | [0.0032550275800664113, 0.025057229409777098] | no |
| D0 | audio | evidence_loss | rand_oc | overlapping | 3040 | 0.00037752580607732417 | [-0.0006962359253432794, 0.0015742040700833142] | [-0.0018523573095353173, 0.0034632233193172056] | no |
| D0 | audio | interference | rand_oc | overlapping | 3040 | 0.012594331780419984 | [0.007761316308038819, 0.017126527741345723] | [0.002721686915601569, 0.02384012134046269] | no |
| D0 | audio | restriction_cost | rand_oc | overlapping | 3040 | -0.000661372065660748 | [-0.0014424762555880913, 0.0001269307150281875] | [-0.002523220326952627, 0.0009623738528536928] | no |
| D0 | audio | physical_loss | rand_oc | overlapping | 3040 | 0.013633229652158055 | [0.008787115233174565, 0.018378078466352032] | [0.0032550275800664113, 0.025057229409777098] | no |
| D0 | audio | evidence_loss | shape | overlapping | 3040 | 0.007007952169349389 | [0.0041370935599389595, 0.009955703646903498] | [0.0013838342006436235, 0.013937841353061874] | no |
| D0 | audio | interference | shape | overlapping | 3040 | 0.009924226120428906 | [0.005262057496083557, 0.014250451405617684] | [3.896469682702631e-05, 0.02016725304022603] | no |
| D0 | audio | restriction_cost | shape | overlapping | 3040 | 0.0032989486376202395 | [0.0013267569384157471, 0.005448472385258975] | [-0.0007136998706167046, 0.008078932625029263] | YES |
| D0 | audio | physical_loss | shape | overlapping | 3040 | 0.013633229652158055 | [0.008787115233174565, 0.018378078466352032] | [0.0032550275800664113, 0.025057229409777098] | no |
| D0_location | audio | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | overlapping | 3040 | 0.0007836296535073487 | [-0.003193868977659499, 0.004619274331086538] | [-0.007987909896181849, 0.008906362598385684] | no |
| D0 | audio | evidence_loss | orc | separable | 3040 | 0.009399380097172061 | [0.006532474228783427, 0.012309470922844035] | [0.0034951413346650338, 0.01628568440272057] | no |
| D0 | audio | interference | orc | separable | 3040 | 0.010884232079604983 | [0.007757843552363032, 0.014155909415420923] | [0.004720687384061584, 0.018097492621816327] | no |
| D0 | audio | restriction_cost | orc | separable | 3040 | -0.01644068197907909 | [-0.01984407256716926, -0.013165197033103409] | [-0.024579014435029602, -0.009757438040214002] | no |
| D0 | audio | physical_loss | orc | separable | 3040 | 0.03672429415585613 | [0.031643680001261505, 0.04180446267348002] | [0.027070851008091364, 0.04834405326853774] | no |
| D0 | audio | evidence_loss | ofit | separable | 3040 | 0.01919393892463454 | [0.012281348535475448, 0.02640916591658544] | [0.005469732852747123, 0.03398675850260489] | no |
| D0 | audio | interference | ofit | separable | 3040 | 0.011104490578877912 | [0.0072525399924902294, 0.014868117485499021] | [0.0037683029912719324, 0.019801718920090368] | no |
| D0 | audio | restriction_cost | ofit | separable | 3040 | -0.006425864652343682 | [-0.01215659054283432, -0.0010758604694317865] | [-0.018829199190023172, 0.005479535570181943] | YES |
| D0 | audio | physical_loss | ofit | separable | 3040 | 0.03672429415585613 | [0.031643680001261505, 0.04180446267348002] | [0.027070851008091364, 0.04834405326853774] | no |
| D0 | audio | evidence_loss | random | separable | 3040 | -0.00036294893284218494 | [-0.004769459776507632, 0.00396698536475585] | [-0.00926171727171718, 0.009045210355434648] | no |
| D0 | audio | interference | random | separable | 3040 | 0.03312163292725497 | [0.02801743435549513, 0.03803719871917268] | [0.023015531202487505, 0.04529205693308043] | no |
| D0 | audio | restriction_cost | random | separable | 3040 | -0.003965610161443349 | [-0.007640023080161964, -0.0003457882227595275] | [-0.012232093078414259, 0.0035261584048444533] | YES |
| D0 | audio | physical_loss | random | separable | 3040 | 0.03672429415585613 | [0.031643680001261505, 0.04180446267348002] | [0.027070851008091364, 0.04834405326853774] | no |
| D0 | audio | evidence_loss | rand_oc | separable | 3040 | -0.0006872033138498231 | [-0.0017753403144884444, 0.00028437745671592787] | [-0.0029263219718241745, 0.0011959299464437583] | no |
| D0 | audio | interference | rand_oc | separable | 3040 | 0.03693370609051679 | [0.03178224748734776, 0.04197900669296999] | [0.026868404175372708, 0.04926743745107581] | no |
| D0 | audio | restriction_cost | rand_oc | separable | 3040 | -0.00047779137918916675 | [-0.0012115472774375704, 0.0001958618020938371] | [-0.0020102505619624357, 0.0010857499586416415] | no |
| D0 | audio | physical_loss | rand_oc | separable | 3040 | 0.03672429415585613 | [0.031643680001261505, 0.04180446267348002] | [0.027070851008091364, 0.04834405326853774] | no |
| D0 | audio | evidence_loss | shape | separable | 3040 | 0.008693918360286915 | [0.006162078213534683, 0.011375048768773903] | [0.00378322852124762, 0.014962742022862513] | no |
| D0 | audio | interference | shape | separable | 3040 | 0.02914698027857678 | [0.0250892644306072, 0.033370150451719566] | [0.021335741535626184, 0.038725361938833164] | no |
| D0 | audio | restriction_cost | shape | separable | 3040 | 0.0011166044830075623 | [-0.00026285526503593465, 0.002621028568155466] | [-0.0018847497558644834, 0.004538136416564698] | no |
| D0 | audio | physical_loss | shape | separable | 3040 | 0.03672429415585613 | [0.031643680001261505, 0.04180446267348002] | [0.027070851008091364, 0.04834405326853774] | no |
| D0_location | audio | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | separable | 3040 | 0.015962890599889923 | [0.012698016225935294, 0.019373122230649718] | [0.009371741759573138, 0.02395577559785006] | no |
| D0 | vision | evidence_loss | orc | all | 21703 | 0.010431145888184445 | [0.00968310626308494, 0.01122927865679334] | [0.009015342470351215, 0.011944532091823744] | no |
| D0 | vision | interference | orc | all | 21703 | 0.0076861211838235854 | [0.007088533954248137, 0.008246307926011146] | [0.006705312451652547, 0.00876692695847391] | no |
| D0 | vision | restriction_cost | orc | all | 21703 | -0.02363668866389008 | [-0.024913183212141917, -0.022383641510956575] | [-0.026294463507006302, -0.021245043342392352] | no |
| D0 | vision | physical_loss | orc | all | 21703 | 0.04175395573589811 | [0.040113550463877025, 0.043366680809549724] | [0.0387619316424829, 0.045167035789674514] | no |
| D0 | vision | evidence_loss | ofit | all | 21703 | 0.05142010520259954 | [0.049670233230753646, 0.05322863052363701] | [0.04823172993324467, 0.055074225046410956] | no |
| D0 | vision | interference | ofit | all | 21703 | 0.04799298370915011 | [0.04631777247949962, 0.04962026437186189] | [0.04506937093424284, 0.05117844351475666] | no |
| D0 | vision | restriction_cost | ofit | all | 21703 | 0.057659133175851536 | [0.05587973149025069, 0.0595277208232675] | [0.054236100570899844, 0.061239737443518065] | no |
| D0 | vision | physical_loss | ofit | all | 21703 | 0.04175395573589811 | [0.040113550463877025, 0.043366680809549724] | [0.0387619316424829, 0.045167035789674514] | no |
| D0 | vision | evidence_loss | random | all | 21703 | 0.044929025720081305 | [0.04351764652704162, 0.04638773297473303] | [0.042207067625003536, 0.047876329575375146] | no |
| D0 | vision | interference | random | all | 21703 | 0.049127693482471785 | [0.0476809321842615, 0.050570345425559195] | [0.04643859327745586, 0.05192057718703769] | no |
| D0 | vision | restriction_cost | random | all | 21703 | 0.052302763466654974 | [0.05083472507019312, 0.05378247588610744] | [0.049429697524941814, 0.05538031749466845] | no |
| D0 | vision | physical_loss | random | all | 21703 | 0.04175395573589811 | [0.040113550463877025, 0.043366680809549724] | [0.0387619316424829, 0.045167035789674514] | no |
| D0 | vision | evidence_loss | rand_oc | all | 21703 | 0.005513342981487128 | [0.005084118963940074, 0.005939058304454554] | [0.0047324904735470755, 0.006374730080407274] | no |
| D0 | vision | interference | rand_oc | all | 21703 | 0.0432790020891358 | [0.04165856874625958, 0.044787667238651116] | [0.04029668977977195, 0.04655447848328074] | no |
| D0 | vision | restriction_cost | rand_oc | all | 21703 | 0.007038389334724819 | [0.006562768082826358, 0.007548806217067557] | [0.006140372817894833, 0.00799934679586382] | no |
| D0 | vision | physical_loss | rand_oc | all | 21703 | 0.04175395573589811 | [0.040113550463877025, 0.043366680809549724] | [0.0387619316424829, 0.045167035789674514] | no |
| D0 | vision | evidence_loss | shape | all | 21703 | 0.009699420101415982 | [0.009085404640599275, 0.01033023172710003] | [0.008609876009670595, 0.010923768049821092] | no |
| D0 | vision | interference | shape | all | 21703 | 0.03997185513662004 | [0.03853096065552465, 0.041379221595495765] | [0.03725670058377452, 0.042815250617342135] | no |
| D0 | vision | restriction_cost | shape | all | 21703 | 0.007917319502137912 | [0.007283241694863577, 0.008552776977690175] | [0.006826191567437478, 0.009124245986422808] | no |
| D0 | vision | physical_loss | shape | all | 21703 | 0.04175395573589811 | [0.040113550463877025, 0.043366680809549724] | [0.0387619316424829, 0.045167035789674514] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | all | 21703 | 0.030675077998614898 | [0.029349439661689715, 0.03197309130806321] | [0.028140347480581834, 0.0334132286992102] | no |
| D0 | vision | evidence_loss | orc | overlapping\|occ0 | 5464 | 0.008120947056828745 | [0.006541072420074361, 0.009697058702588192] | [0.005591512697158226, 0.011099858775989301] | no |
| D0 | vision | interference | orc | overlapping\|occ0 | 5464 | 0.00628328110988267 | [0.005308632069115928, 0.0072673504243667775] | [0.004725969186117021, 0.008009153313654252] | no |
| D0 | vision | restriction_cost | orc | overlapping\|occ0 | 5464 | -0.02227113600436703 | [-0.024442428750170855, -0.02024429341990452] | [-0.026147349701364744, -0.018638469069489537] | no |
| D0 | vision | physical_loss | orc | overlapping\|occ0 | 5464 | 0.036675364171078445 | [0.034031675744548705, 0.03935420139476708] | [0.032138074054724845, 0.041717779705234354] | no |
| D0 | vision | evidence_loss | ofit | overlapping\|occ0 | 5464 | 0.050587232002326 | [0.0477290512548103, 0.05337824540546336] | [0.046035754612921, 0.05579215173029773] | no |
| D0 | vision | interference | ofit | overlapping\|occ0 | 5464 | 0.04235518139034963 | [0.03942101308188094, 0.045227416274855194] | [0.03758438170711393, 0.047368304721776715] | no |
| D0 | vision | restriction_cost | ofit | overlapping\|occ0 | 5464 | 0.05626704922159719 | [0.05311139572853884, 0.05942325653952781] | [0.05112603630769446, 0.061943342155873056] | no |
| D0 | vision | physical_loss | ofit | overlapping\|occ0 | 5464 | 0.036675364171078445 | [0.034031675744548705, 0.03935420139476708] | [0.032138074054724845, 0.041717779705234354] | no |
| D0 | vision | evidence_loss | random | overlapping\|occ0 | 5464 | 0.04619082501226767 | [0.04371951452273797, 0.04861655693668497] | [0.0419981589370377, 0.050564915900416604] | no |
| D0 | vision | interference | random | overlapping\|occ0 | 5464 | 0.043764369621382665 | [0.0411988525027208, 0.04633295143556074] | [0.03943744375266152, 0.04813331459424442] | no |
| D0 | vision | restriction_cost | random | overlapping\|occ0 | 5464 | 0.05327983046257189 | [0.05053327010136245, 0.056225350659570204] | [0.04866738879391103, 0.05826102437500031] | no |
| D0 | vision | physical_loss | random | overlapping\|occ0 | 5464 | 0.036675364171078445 | [0.034031675744548705, 0.03935420139476708] | [0.032138074054724845, 0.041717779705234354] | no |
| D0 | vision | evidence_loss | rand_oc | overlapping\|occ0 | 5464 | 0.005333770042415069 | [0.004559945351357291, 0.006047332777732586] | [0.00414199647688692, 0.0066364077467528345] | no |
| D0 | vision | interference | rand_oc | overlapping\|occ0 | 5464 | 0.03866653153542768 | [0.03617945281845265, 0.04137230383691641] | [0.03423654287372617, 0.04369219501508005] | no |
| D0 | vision | restriction_cost | rand_oc | overlapping\|occ0 | 5464 | 0.007324937406764302 | [0.006357699124885823, 0.0083029966511609] | [0.00567606212143017, 0.009104238223291173] | no |
| D0 | vision | physical_loss | rand_oc | overlapping\|occ0 | 5464 | 0.036675364171078445 | [0.034031675744548705, 0.03935420139476708] | [0.032138074054724845, 0.041717779705234354] | no |
| D0 | vision | evidence_loss | shape | overlapping\|occ0 | 5464 | 0.010194581448542905 | [0.008831689691738295, 0.01149562887167098] | [0.008196291282214772, 0.012765036565353704] | no |
| D0 | vision | interference | shape | overlapping\|occ0 | 5464 | 0.03479966374411126 | [0.032335180106894776, 0.03723335961935106] | [0.030796763723577175, 0.03915497350142105] | no |
| D0 | vision | restriction_cost | shape | overlapping\|occ0 | 5464 | 0.008318881021575722 | [0.006935485979053215, 0.009753213796741555] | [0.006203724326047542, 0.010796013895749289] | no |
| D0 | vision | physical_loss | shape | overlapping\|occ0 | 5464 | 0.036675364171078445 | [0.034031675744548705, 0.03935420139476708] | [0.032138074054724845, 0.041717779705234354] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | overlapping\|occ0 | 5464 | 0.029596073411131334 | [0.027432645225857113, 0.031882485669236675] | [0.025647918296353354, 0.03387601589151957] | no |
| D0 | vision | evidence_loss | orc | overlapping\|occ1-30 | 2568 | 0.009981352617775913 | [0.007262395432902802, 0.013094393290234473] | [0.0065361076224111055, 0.014313758431301522] | no |
| D0 | vision | interference | orc | overlapping\|occ1-30 | 2568 | 0.006042264767367032 | [0.004490385380222668, 0.007663772941621966] | [0.003859432766790913, 0.008631882785997844] | no |
| D0 | vision | restriction_cost | orc | overlapping\|occ1-30 | 2568 | -0.02285599896265858 | [-0.025804285259308567, -0.020030132535341662] | [-0.027725115342457127, -0.018582521766132995] | no |
| D0 | vision | physical_loss | orc | overlapping\|occ1-30 | 2568 | 0.03887961634780152 | [0.03422864280843326, 0.04414965561974823] | [0.03261567998131691, 0.046571775747717425] | no |
| D0 | vision | evidence_loss | ofit | overlapping\|occ1-30 | 2568 | 0.055333046708398524 | [0.0506169090461021, 0.06072247093622793] | [0.04830449183976363, 0.06326054994178269] | no |
| D0 | vision | interference | ofit | overlapping\|occ1-30 | 2568 | 0.04152503548342341 | [0.03782942690328756, 0.04530364422298383] | [0.0354263406544167, 0.04788091451576179] | no |
| D0 | vision | restriction_cost | ofit | overlapping\|occ1-30 | 2568 | 0.05797846584402041 | [0.053744083635037854, 0.06247546274680471] | [0.05081810390742688, 0.06500743423788449] | no |
| D0 | vision | physical_loss | ofit | overlapping\|occ1-30 | 2568 | 0.03887961634780152 | [0.03422864280843326, 0.04414965561974823] | [0.03261567998131691, 0.046571775747717425] | no |
| D0 | vision | evidence_loss | random | overlapping\|occ1-30 | 2568 | 0.04467633482665096 | [0.040675453957679596, 0.048954411902893305] | [0.0385448141170626, 0.05116659656781436] | no |
| D0 | vision | interference | random | overlapping\|occ1-30 | 2568 | 0.046502481671558016 | [0.04289778260814462, 0.05005705128424721] | [0.04121881572904418, 0.05206248795216174] | no |
| D0 | vision | restriction_cost | random | overlapping\|occ1-30 | 2568 | 0.052299200150407454 | [0.0484706528391046, 0.05611997321833905] | [0.04652172701608501, 0.05866244710902219] | no |
| D0 | vision | physical_loss | random | overlapping\|occ1-30 | 2568 | 0.03887961634780152 | [0.03422864280843326, 0.04414965561974823] | [0.03261567998131691, 0.046571775747717425] | no |
| D0 | vision | evidence_loss | rand_oc | overlapping\|occ1-30 | 2568 | 0.004777545031321532 | [0.003381113857562623, 0.006088458266044563] | [0.0028939709945282072, 0.006687839865571378] | no |
| D0 | vision | interference | rand_oc | overlapping\|occ1-30 | 2568 | 0.040826445551611835 | [0.036494451635235556, 0.04576950725212098] | [0.03471232489113107, 0.048173406739079626] | no |
| D0 | vision | restriction_cost | rand_oc | overlapping\|occ1-30 | 2568 | 0.006724374235131845 | [0.005496170840033461, 0.008039898334233466] | [0.004865434153250182, 0.00891821663571247] | no |
| D0 | vision | physical_loss | rand_oc | overlapping\|occ1-30 | 2568 | 0.03887961634780152 | [0.03422864280843326, 0.04414965561974823] | [0.03261567998131691, 0.046571775747717425] | no |
| D0 | vision | evidence_loss | shape | overlapping\|occ1-30 | 2568 | 0.008652337693803275 | [0.0064475468283353285, 0.01153825745483939] | [0.005769539976919001, 0.012666631540933452] | no |
| D0 | vision | interference | shape | overlapping\|occ1-30 | 2568 | 0.03712620478604553 | [0.03323276494510066, 0.04128488522174811] | [0.03150005739440596, 0.04359341315031105] | no |
| D0 | vision | restriction_cost | shape | overlapping\|occ1-30 | 2568 | 0.00689892613204728 | [0.005339581870562009, 0.008486234031254782] | [0.0043823340809858126, 0.00960710662408751] | no |
| D0 | vision | physical_loss | shape | overlapping\|occ1-30 | 2568 | 0.03887961634780152 | [0.03422864280843326, 0.04414965561974823] | [0.03261567998131691, 0.046571775747717425] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | overlapping\|occ1-30 | 2568 | 0.029580373197790426 | [0.026608563361707454, 0.03276407426326641] | [0.025059679832850068, 0.0347136807279578] | no |
| D0 | vision | evidence_loss | orc | overlapping\|occ30-60 | 2100 | 0.016749281203127797 | [0.01324626599833598, 0.020764601987319595] | [0.012180249750022635, 0.022566151098185057] | no |
| D0 | vision | interference | orc | overlapping\|occ30-60 | 2100 | 0.0093862074335354 | [0.0071067477242292, 0.011761732483368642] | [0.006303332970347799, 0.012963039971053126] | no |
| D0 | vision | restriction_cost | orc | overlapping\|occ30-60 | 2100 | -0.026025267105518723 | [-0.02962638737143966, -0.02238929707538287] | [-0.03167819867553608, -0.02017227972969153] | no |
| D0 | vision | physical_loss | orc | overlapping\|occ30-60 | 2100 | 0.05216075574218192 | [0.04674864350621621, 0.05821723861531751] | [0.04377275376636899, 0.061724577612866316] | no |
| D0 | vision | evidence_loss | ofit | overlapping\|occ30-60 | 2100 | 0.05431817892244198 | [0.04920750065961532, 0.05979920612458138] | [0.046759883725366574, 0.06299867269362326] | no |
| D0 | vision | interference | ofit | overlapping\|occ30-60 | 2100 | 0.05286375695272678 | [0.04813368183996987, 0.05758375488292811] | [0.04564681005550439, 0.060132320842626416] | no |
| D0 | vision | restriction_cost | ofit | overlapping\|occ30-60 | 2100 | 0.05502118013298684 | [0.05030090640160454, 0.059675874494935006] | [0.04757310267577901, 0.0630745120169378] | no |
| D0 | vision | physical_loss | ofit | overlapping\|occ30-60 | 2100 | 0.05216075574218192 | [0.04674864350621621, 0.05821723861531751] | [0.04377275376636899, 0.061724577612866316] | no |
| D0 | vision | evidence_loss | random | overlapping\|occ30-60 | 2100 | 0.04674391555923196 | [0.041768077920420324, 0.05239316282752696] | [0.039960081589193105, 0.0550298743464012] | no |
| D0 | vision | interference | random | overlapping\|occ30-60 | 2100 | 0.0552642488545683 | [0.05129578500157127, 0.059336228051065136] | [0.04890114305160011, 0.06162753794551196] | no |
| D0 | vision | restriction_cost | random | overlapping\|occ30-60 | 2100 | 0.04984740867161835 | [0.04553712849938427, 0.05404810859582981] | [0.04320238417472071, 0.05649332443580821] | no |
| D0 | vision | physical_loss | random | overlapping\|occ30-60 | 2100 | 0.05216075574218192 | [0.04674864350621621, 0.05821723861531751] | [0.04377275376636899, 0.061724577612866316] | no |
| D0 | vision | evidence_loss | rand_oc | overlapping\|occ30-60 | 2100 | 0.00516601704782189 | [0.0040197427425177085, 0.006283417838470066] | [0.0034332151530258263, 0.007043321218349669] | no |
| D0 | vision | interference | rand_oc | overlapping\|occ30-60 | 2100 | 0.05342707448930092 | [0.048171636363573765, 0.05926487969145782] | [0.04549031803776375, 0.06204938429166957] | no |
| D0 | vision | restriction_cost | rand_oc | overlapping\|occ30-60 | 2100 | 0.006432335794940884 | [0.004943559770495689, 0.007860932365393487] | [0.004143519682349521, 0.008757096965241065] | no |
| D0 | vision | physical_loss | rand_oc | overlapping\|occ30-60 | 2100 | 0.05216075574218192 | [0.04674864350621621, 0.05821723861531751] | [0.04377275376636899, 0.061724577612866316] | no |
| D0 | vision | evidence_loss | shape | overlapping\|occ30-60 | 2100 | 0.011140569087425426 | [0.008443542678049205, 0.014625683402491997] | [0.00773509346951746, 0.016183109309570096] | no |
| D0 | vision | interference | shape | overlapping\|occ30-60 | 2100 | 0.048096243759247835 | [0.04402618322456977, 0.05230356641293558] | [0.04179051738010984, 0.055012398514007875] | no |
| D0 | vision | restriction_cost | shape | overlapping\|occ30-60 | 2100 | 0.0070760571044913385 | [0.0051331222794285284, 0.00896428305607036] | [0.004358333521626304, 0.00992051636117384] | no |
| D0 | vision | physical_loss | shape | overlapping\|occ30-60 | 2100 | 0.05216075574218192 | [0.04674864350621621, 0.05821723861531751] | [0.04377275376636899, 0.061724577612866316] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | overlapping\|occ30-60 | 2100 | 0.032457602900459605 | [0.028529158773897275, 0.036252697129561466] | [0.026249465477972713, 0.03846692730444508] | no |
| D0 | vision | evidence_loss | orc | separable\|occ0 | 6282 | 0.00843698157444478 | [0.00713068953427449, 0.009744669269423923] | [0.0062561895032873715, 0.010883865467398087] | no |
| D0 | vision | interference | orc | separable\|occ0 | 6282 | 0.0073282671453288595 | [0.00640497725716678, 0.00825131854481676] | [0.005824499329022091, 0.008961645780720435] | no |
| D0 | vision | restriction_cost | orc | separable\|occ0 | 6282 | -0.02180388791849232 | [-0.023500542137686736, -0.020269868245945826] | [-0.02485826986004415, -0.018853892884173596] | no |
| D0 | vision | physical_loss | orc | separable\|occ0 | 6282 | 0.037569136638265964 | [0.03539802545813816, 0.03986425932663227] | [0.033516621596148974, 0.042026977152766314] | no |
| D0 | vision | evidence_loss | ofit | separable\|occ0 | 6282 | 0.04924011072144557 | [0.046951525482215144, 0.05164208474693675] | [0.04504436500529355, 0.053734769000478494] | no |
| D0 | vision | interference | ofit | separable\|occ0 | 6282 | 0.04549453360343955 | [0.04293805229086702, 0.048003117322134525] | [0.040939011532406006, 0.05019772156058876] | no |
| D0 | vision | restriction_cost | ofit | separable\|occ0 | 6282 | 0.057165507686619155 | [0.054440317888360776, 0.059926522158372963] | [0.05246163168438884, 0.06214662401939756] | no |
| D0 | vision | physical_loss | ofit | separable\|occ0 | 6282 | 0.037569136638265964 | [0.03539802545813816, 0.03986425932663227] | [0.033516621596148974, 0.042026977152766314] | no |
| D0 | vision | evidence_loss | random | separable\|occ0 | 6282 | 0.043217633944468044 | [0.04121909320866559, 0.04525681436370085] | [0.03983177212456363, 0.04711622186614362] | no |
| D0 | vision | interference | random | separable\|occ0 | 6282 | 0.04496951632450708 | [0.04266883893130787, 0.047231685585255166] | [0.04089890400813203, 0.049207362116930414] | no |
| D0 | vision | restriction_cost | random | separable\|occ0 | 6282 | 0.05061801363070917 | [0.04828164570552322, 0.05291436021245037] | [0.046716811823443304, 0.05474432683327544] | no |
| D0 | vision | physical_loss | random | separable\|occ0 | 6282 | 0.037569136638265964 | [0.03539802545813816, 0.03986425932663227] | [0.033516621596148974, 0.042026977152766314] | no |
| D0 | vision | evidence_loss | rand_oc | separable\|occ0 | 6282 | 0.005598382672413425 | [0.0049478242708775174, 0.006311806094940161] | [0.0044035284779039945, 0.006926961753942805] | no |
| D0 | vision | interference | rand_oc | separable\|occ0 | 6282 | 0.038793474607525684 | [0.036701405819369814, 0.040975652135752286] | [0.034856335712848144, 0.04282161315723025] | no |
| D0 | vision | restriction_cost | rand_oc | separable\|occ0 | 6282 | 0.006822720641673145 | [0.0059645441056348815, 0.007658167662896057] | [0.005295322819884094, 0.008334513352616054] | no |
| D0 | vision | physical_loss | rand_oc | separable\|occ0 | 6282 | 0.037569136638265964 | [0.03539802545813816, 0.03986425932663227] | [0.033516621596148974, 0.042026977152766314] | no |
| D0 | vision | evidence_loss | shape | separable\|occ0 | 6282 | 0.009592435838251137 | [0.008629144769424182, 0.010592073551941908] | [0.007813068532513392, 0.011502163258078953] | no |
| D0 | vision | interference | shape | separable\|occ0 | 6282 | 0.03608509345111948 | [0.034104030828408606, 0.038124955451251434] | [0.0325254198179227, 0.039888738513118756] | no |
| D0 | vision | restriction_cost | shape | separable\|occ0 | 6282 | 0.008108392651104654 | [0.006994067698314225, 0.009242440863161056] | [0.006121939085321061, 0.010107607549911897] | no |
| D0 | vision | physical_loss | shape | separable\|occ0 | 6282 | 0.037569136638265964 | [0.03539802545813816, 0.03986425932663227] | [0.033516621596148974, 0.042026977152766314] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | separable\|occ0 | 6282 | 0.028626608560165467 | [0.026957298811073876, 0.030414561512642227] | [0.025479827977656466, 0.03182677022821484] | no |
| D0 | vision | evidence_loss | orc | separable\|occ1-30 | 2861 | 0.00892199350037078 | [0.007499728429884536, 0.010439407674269882] | [0.00651214441992745, 0.011506262900436789] | no |
| D0 | vision | interference | orc | separable\|occ1-30 | 2861 | 0.007833492809568318 | [0.0065104915161221105, 0.009207432673898378] | [0.005611079166638893, 0.010243369896052491] | no |
| D0 | vision | restriction_cost | orc | separable\|occ1-30 | 2861 | -0.023158143232871863 | [-0.025409254494653657, -0.020955711178193535] | [-0.02710896862947794, -0.019427536487837578] | no |
| D0 | vision | physical_loss | orc | separable\|occ1-30 | 2861 | 0.03991362954281096 | [0.03703611729719523, 0.042831129903552353] | [0.03490607715895282, 0.044986644685823966] | no |
| D0 | vision | evidence_loss | ofit | separable\|occ1-30 | 2861 | 0.049723163527855836 | [0.0467716938690134, 0.0529175548480705] | [0.04413698912480655, 0.055608811944410495] | no |
| D0 | vision | interference | ofit | separable\|occ1-30 | 2861 | 0.04881326137506952 | [0.04560299525530736, 0.052209557782030284] | [0.0432030300332253, 0.054570474312234836] | no |
| D0 | vision | restriction_cost | ofit | separable\|occ1-30 | 2861 | 0.058622795360114395 | [0.05526087855514996, 0.06229175329629067] | [0.05274420512801923, 0.06463819434321603] | no |
| D0 | vision | physical_loss | ofit | separable\|occ1-30 | 2861 | 0.03991362954281096 | [0.03703611729719523, 0.042831129903552353] | [0.03490607715895282, 0.044986644685823966] | no |
| D0 | vision | evidence_loss | random | separable\|occ1-30 | 2861 | 0.044139035513080536 | [0.04159022779687794, 0.04694428306734482] | [0.0396164423036929, 0.048937558185193394] | no |
| D0 | vision | interference | random | separable\|occ1-30 | 2861 | 0.04765417370941186 | [0.0445975568058757, 0.05063749258387588] | [0.04274381657986128, 0.05285977900955452] | no |
| D0 | vision | restriction_cost | random | separable\|occ1-30 | 2861 | 0.05187957967968143 | [0.04891440028431283, 0.05495424316105862] | [0.046678513337370324, 0.05757288059028847] | no |
| D0 | vision | physical_loss | random | separable\|occ1-30 | 2861 | 0.03991362954281096 | [0.03703611729719523, 0.042831129903552353] | [0.03490607715895282, 0.044986644685823966] | no |
| D0 | vision | evidence_loss | rand_oc | separable\|occ1-30 | 2861 | 0.00539555871360171 | [0.0044873863914674135, 0.006372335641949079] | [0.003890639903627912, 0.007101202325398646] | no |
| D0 | vision | interference | rand_oc | separable\|occ1-30 | 2861 | 0.04103299484876748 | [0.038220127740558885, 0.04394131133729538] | [0.03619088929249134, 0.04604258664401592] | no |
| D0 | vision | restriction_cost | rand_oc | separable\|occ1-30 | 2861 | 0.006514924019558231 | [0.0054511266145921555, 0.007691646894940592] | [0.0046895922533195, 0.008461856714131957] | no |
| D0 | vision | physical_loss | rand_oc | separable\|occ1-30 | 2861 | 0.03991362954281096 | [0.03703611729719523, 0.042831129903552353] | [0.03490607715895282, 0.044986644685823966] | no |
| D0 | vision | evidence_loss | shape | separable\|occ1-30 | 2861 | 0.009020643730607588 | [0.007777231495033639, 0.010354977652294805] | [0.0069710669310578096, 0.011327361280849645] | no |
| D0 | vision | interference | shape | separable\|occ1-30 | 2861 | 0.03806828137271906 | [0.03537060022671924, 0.040814021829288435] | [0.033405926203092, 0.0427769630721229] | no |
| D0 | vision | restriction_cost | shape | separable\|occ1-30 | 2861 | 0.007175295560515688 | [0.00591586279920915, 0.008420285989478643] | [0.004890827645631836, 0.009458979347951433] | no |
| D0 | vision | physical_loss | shape | separable\|occ1-30 | 2861 | 0.03991362954281096 | [0.03703611729719523, 0.042831129903552353] | [0.03490607715895282, 0.044986644685823966] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | separable\|occ1-30 | 2861 | 0.02967306725243009 | [0.02728366901300255, 0.032175416738759045] | [0.025641154434269852, 0.033811263799214196] | no |
| D0 | vision | evidence_loss | orc | separable\|occ30-60 | 2428 | 0.017243926827421114 | [0.01508855109048409, 0.019473187366475127] | [0.013813752732647368, 0.021435240588182396] | no |
| D0 | vision | interference | orc | separable\|occ30-60 | 2428 | 0.00986247455205629 | [0.008257852381795178, 0.011627573600165511] | [0.0071653636658844146, 0.012820552215891201] | no |
| D0 | vision | restriction_cost | orc | separable\|occ30-60 | 2428 | -0.025967554159610967 | [-0.028438394452112062, -0.02350265637663563] | [-0.03073708768286483, -0.022042086356575973] | no |
| D0 | vision | physical_loss | orc | separable\|occ30-60 | 2428 | 0.05307395553908837 | [0.049611503703134184, 0.05662635803491832] | [0.047028856720623145, 0.059826116669202636] | no |
| D0 | vision | evidence_loss | ofit | separable\|occ30-60 | 2428 | 0.05157998251785747 | [0.0476628790841501, 0.05540768337248815] | [0.04522604217806489, 0.05847603779130051] | no |
| D0 | vision | interference | ofit | separable\|occ30-60 | 2428 | 0.06082952116064396 | [0.05679035303609786, 0.06512241546702963] | [0.053856803369036296, 0.068010086655256] | no |
| D0 | vision | restriction_cost | ofit | separable\|occ30-60 | 2428 | 0.05933554813941305 | [0.055184578346397936, 0.06370478136432582] | [0.05184329635841385, 0.06673801886326643] | no |
| D0 | vision | physical_loss | ofit | separable\|occ30-60 | 2428 | 0.05307395553908837 | [0.049611503703134184, 0.05662635803491832] | [0.047028856720623145, 0.059826116669202636] | no |
| D0 | vision | evidence_loss | random | separable\|occ30-60 | 2428 | 0.04331889071740908 | [0.04023762514409382, 0.04624648163709832] | [0.03812957015153471, 0.04881134113515749] | no |
| D0 | vision | interference | random | separable\|occ30-60 | 2428 | 0.06272536309660195 | [0.05907280004651082, 0.06647167013454941] | [0.056906224393565, 0.06873045739315131] | no |
| D0 | vision | restriction_cost | random | separable\|occ30-60 | 2428 | 0.05297029827492267 | [0.049658220155708824, 0.05656852821000279] | [0.047076170456460245, 0.0588679137156181] | no |
| D0 | vision | physical_loss | random | separable\|occ30-60 | 2428 | 0.05307395553908837 | [0.049611503703134184, 0.05662635803491832] | [0.047028856720623145, 0.059826116669202636] | no |
| D0 | vision | evidence_loss | rand_oc | separable\|occ30-60 | 2428 | 0.006417449444129003 | [0.005236363337031485, 0.007570349342196779] | [0.0044618536740672595, 0.008577266891007851] | no |
| D0 | vision | interference | rand_oc | separable\|occ30-60 | 2428 | 0.05446268778527477 | [0.051062731565285104, 0.05800612323599661] | [0.04842293312260578, 0.06098312663568375] | no |
| D0 | vision | restriction_cost | rand_oc | separable\|occ30-60 | 2428 | 0.007806181690315402 | [0.006471439373206097, 0.009097737700138714] | [0.005639397340068773, 0.010176073311740233] | no |
| D0 | vision | physical_loss | rand_oc | separable\|occ30-60 | 2428 | 0.05307395553908837 | [0.049611503703134184, 0.05662635803491832] | [0.047028856720623145, 0.059826116669202636] | no |
| D0 | vision | evidence_loss | shape | separable\|occ30-60 | 2428 | 0.009663197916085109 | [0.008354129505880842, 0.010936197625510116] | [0.007581000366800069, 0.012038679052364783] | no |
| D0 | vision | interference | shape | separable\|occ30-60 | 2428 | 0.05106927020429166 | [0.047737590045009465, 0.054303230467364884] | [0.04560553018150611, 0.0570987265646848] | no |
| D0 | vision | restriction_cost | shape | separable\|occ30-60 | 2428 | 0.007658512581288394 | [0.005871472873266185, 0.009305022580161956] | [0.0050241266691487966, 0.010403152370923107] | no |
| D0 | vision | physical_loss | shape | separable\|occ30-60 | 2428 | 0.05307395553908837 | [0.049611503703134184, 0.05662635803491832] | [0.047028856720623145, 0.059826116669202636] | no |
| D0_location | vision | location_c_diff_rand_oc_minus_orc | rand_oc_minus_orc | separable\|occ30-60 | 2428 | 0.03377373584992637 | [0.03092024714307646, 0.036608844531076996] | [0.029342618651377425, 0.03911653532467825] | no |
| D1_E03 | audio | i_mean | full_attention_i | all | 6080 | 0.6800773638583263 | [0.6730906575006197, 0.6870675537792629] | [0.6515532965584073, 0.7118337373414161] | no |
| D1_E03 | audio | i_max | full_attention_i | all | 6080 | 3.0652931100574503 | [3.0340003594203693, 3.0969387182629293] | [2.933978150505764, 3.208273481975602] | no |
| D1_E03 | audio | ii_mean | full_attention_i | all | 6080 | 0.0 | [0.0, 0.0] | [0.0, 0.0] | no |
| D1_E03 | audio | ii_max | full_attention_i | all | 6080 | 0.0 | [0.0, 0.0] | [0.0, 0.0] | no |
| D1_E03 | vision | i_mean | full_attention_i | all | 21703 | 0.1829829486423253 | [0.18222142890540333, 0.1837528581023591] | [0.18121608993113256, 0.18489213169981264] | no |
| D1_E03 | vision | i_max | full_attention_i | all | 21703 | 0.9162564523294142 | [0.9118252251770468, 0.9207079420190629] | [0.9062284895770536, 0.9270978642972567] | no |
| D1_E03 | vision | ii_mean | full_attention_i | all | 21703 | 0.0 | [0.0, 0.0] | [0.0, 0.0] | no |
| D1_E03 | vision | ii_max | full_attention_i | all | 21703 | 0.0 | [0.0, 0.0] | [0.0, 0.0] | no |
| D1r | audio | claim_fraction | d1r_subset500 | all | 500 | 0.7163749999999999 | [0.6991800685819768, 0.7334396017345108] | [0.6624653258414156, 0.7648107592892576] | no |
| D1r | audio | intact_brier | d1r_subset500 | all | 500 | 0.468112235214283 | [0.45418094798232156, 0.48097653948437236] | [0.4486885855370084, 0.4844925918025693] | no |
| D1r | audio | intact_ap | d1r_subset500 | all | 500 | 0.10409275550185933 | [0.08262643961922451, 0.14632876527339184] | [0.0872530952003947, 0.18457699247082476] | no |
| D1r | audio | restricted_before_brier | d1r_subset500 | all | 500 | 0.4762498901284085 | [0.46282777943983283, 0.4892841588528337] | [0.4576009135007913, 0.49440070245313716] | no |
| D1r | audio | restricted_before_ap | d1r_subset500 | all | 500 | 0.046197943244203614 | [0.038759577620761085, 0.06862648521957285] | [0.044039802268825964, 0.10037009362255656] | no |
| D1r | audio | random_perturbation_norm_mean | d1r_subset500 | all | 500 | 0.09849739796324737 | [0.09795388067895464, 0.09900519868139747] | [0.09706262119832562, 0.10004694534394726] | no |
| D1r | audio | random_restricted_after_brier | d1r_subset500 | all | 500 | 0.4762498901284085 | [0.4628277794398328, 0.4892841588528337] | [0.4576009135007913, 0.49440070245313716] | no |
| D1r | audio | random_restricted_after_ap | d1r_subset500 | all | 500 | 0.046197943244203614 | [0.038759577620761085, 0.06862648521957285] | [0.044039802268825964, 0.10037009362255656] | no |
| D1r | audio | random_fork_only_brier | d1r_subset500 | all | 500 | 0.44948913190585 | [0.43516931943253473, 0.464181492640437] | [0.42642048466265936, 0.4699289190609464] | no |
| D1r | audio | random_fork_only_ap | d1r_subset500 | all | 500 | 0.07730930206071912 | [0.06456745481739286, 0.11089023207093504] | [0.07023604150072683, 0.15157877731278263] | no |
| D1r | audio | trained_perturbation_norm_mean | d1r_subset500 | all | 500 | 0.10079385552555321 | [0.10021543436349702, 0.10133531922898355] | [0.09926345826777681, 0.10249961554867268] | no |
| D1r | audio | trained_restricted_after_brier | d1r_subset500 | all | 500 | 0.4762498901284085 | [0.46282777943983283, 0.4892841588528337] | [0.4576009135007913, 0.49440070245313716] | no |
| D1r | audio | trained_restricted_after_ap | d1r_subset500 | all | 500 | 0.046197943244203614 | [0.038759577620761085, 0.06862648521957285] | [0.044039802268825964, 0.10037009362255656] | no |
| D1r | audio | trained_fork_only_brier | d1r_subset500 | all | 500 | 0.4479348014177087 | [0.4332374831963578, 0.4626935877045987] | [0.4243451616375256, 0.46823441517910197] | no |
| D1r | audio | trained_fork_only_ap | d1r_subset500 | all | 500 | 0.07556972704103891 | [0.06254498469798692, 0.1087662266199862] | [0.06913525979617677, 0.15017426275197956] | no |
| D1r | vision | claim_fraction | d1r_subset500 | all | 500 | 0.5164591836734694 | [0.5105403698979595, 0.5225517152188909] | [0.5056227514165478, 0.5272851219072556] | no |
| D1r | vision | intact_brier | d1r_subset500 | all | 500 | 0.176094468644845 | [0.16445968307973474, 0.18766314826847294] | [0.15890895231548316, 0.1931667710027544] | no |
| D1r | vision | intact_ap | d1r_subset500 | all | 500 | 0.7475984339490048 | [0.7236443092714799, 0.7692655057332057] | [0.7209720213869785, 0.7851956789941815] | no |
| D1r | vision | restricted_before_brier | d1r_subset500 | all | 500 | 0.23511196733810535 | [0.22215037858329034, 0.2484944403551894] | [0.217345657571698, 0.25328508990542764] | no |
| D1r | vision | restricted_before_ap | d1r_subset500 | all | 500 | 0.6221582078506677 | [0.5963469029953934, 0.6515682046507664] | [0.5932475377897313, 0.671251707696787] | no |
| D1r | vision | random_perturbation_norm_mean | d1r_subset500 | all | 500 | 0.10325885131781298 | [0.10220272466226756, 0.10438818370063474] | [0.1014280559066658, 0.1052791998234942] | no |
| D1r | vision | random_restricted_after_brier | d1r_subset500 | all | 500 | 0.23511196733810535 | [0.22215037858329034, 0.2484944403551894] | [0.217345657571698, 0.25328508990542764] | no |
| D1r | vision | random_restricted_after_ap | d1r_subset500 | all | 500 | 0.6221582078506677 | [0.5963469029953934, 0.6515682046507664] | [0.5932475377897313, 0.671251707696787] | no |
| D1r | vision | random_fork_only_brier | d1r_subset500 | all | 500 | 0.2940738434880736 | [0.28064221829578195, 0.30831523049930426] | [0.2735625546464974, 0.3138272147704819] | no |
| D1r | vision | random_fork_only_ap | d1r_subset500 | all | 500 | 0.4660834197839541 | [0.4346519068936069, 0.501397920543424] | [0.4380561677588546, 0.5289585370228614] | no |
| D1r | vision | trained_perturbation_norm_mean | d1r_subset500 | all | 500 | 0.11130716193446683 | [0.1093624173484898, 0.11344684616394625] | [0.10793881551443434, 0.11522182909642689] | no |
| D1r | vision | trained_restricted_after_brier | d1r_subset500 | all | 500 | 0.23511196733810535 | [0.22215037858329034, 0.2484944403551894] | [0.217345657571698, 0.25328508990542764] | no |
| D1r | vision | trained_restricted_after_ap | d1r_subset500 | all | 500 | 0.6221582078506677 | [0.5963469029953934, 0.6515682046507664] | [0.5932475377897313, 0.671251707696787] | no |
| D1r | vision | trained_fork_only_brier | d1r_subset500 | all | 500 | 0.3016224732097388 | [0.28798184256278475, 0.3157674653617992] | [0.28130295062766497, 0.32133600385554006] | no |
| D1r | vision | trained_fork_only_ap | d1r_subset500 | all | 500 | 0.45760548284464475 | [0.4260475787561466, 0.49375220576751033] | [0.4291919131563124, 0.5218145242733638] | no |
| S2 | audio | separable_minus_overlapping_gap | raw_stratum_gap | all | 6080 | 0.023091064503698158 | [0.015569032088952203, 0.03075603720681674] | [0.004059071676569245, 0.04255447112293119] | no |
| S2 | audio | old_class_fe_adjusted_stratum_gap | old_class_fe | all | 6080 | 0.030329387004421456 | [0.018261349652167972, 0.04320928133946003] | [0.005900437848420655, 0.0576455326356878] | no |

## 6. Conclusions that change (CI crossing 0)

Of 250 CI rows, **7** change zero-exclusion status; all are audio D0 cells where the original CI excluded 0 and the corrected CI crosses 0 (no vision/location/D1/D1r/S2 conclusion changes; no direction reversal to a new significant effect):

| Stream | Mask | Stratum | Quantity | Point | Original 95% CI | Corrected 95% CI |
|---|---|---|---|---:|---|---|
| audio | random | all | restriction_cost | -0.0034677790123517718 | [-0.006000167328328584, -0.0008730403012453123] | [-0.00904614696483649, 0.002384949396416525] |
| audio | rand_oc | all | restriction_cost | -0.0008259902108722073 | [-0.0013648813512598694, -0.00023788016525384866] | [-0.0021185246278576405, 0.0004366545074561553] |
| audio | shape | all | restriction_cost | 0.001747223390596538 | [0.0004492662727178765, 0.0030818462120122225] | [-0.0009670430558462792, 0.005106528045327565] |
| audio | orc | overlapping | interference | 0.002933907463277282 | [0.00034782905623488894, 0.005498610445176283] | [-0.0026679415945880455, 0.008971882148640297] |
| audio | shape | overlapping | restriction_cost | 0.0032989486376202395 | [0.0013267569384157471, 0.005448472385258975] | [-0.0007136998706167046, 0.008078932625029263] |
| audio | ofit | separable | restriction_cost | -0.006425864652343682 | [-0.01215659054283432, -0.0010758604694317865] | [-0.018829199190023172, 0.005479535570181943] |
| audio | random | separable | restriction_cost | -0.003965610161443349 | [-0.007640023080161964, -0.0003457882227595275] | [-0.012232093078414259, 0.0035261584048444533] |

**Unchanged headline conclusions.** D0 oracle evidence loss/interference/restriction cost/physical loss remain nonzero in both modalities; location `c(rand_oc) − c(orc)` remains positive with CI excluding 0 overall in both streams and in audio separable (audio overall corrected CI [0.007345334285356584, 0.01944717364311572]; audio overlapping still crosses 0; vision overall corrected CI [0.028140347480581834, 0.0334132286992102]); S2 raw gap stays positive (corrected CI [0.004059071676569245, 0.04255447112293119]) and old-class-FE adjusted gap stays positive (corrected CI [0.005900437848420655, 0.0576455326356878]); D1 E03 `i_mean/i_max` and D1r summary values remain nonzero where originally nonzero (all corrected CIs are wider; median corrected/original width ratios: D0 audio 2.22, D0 vision 1.73, location audio 2.18, location vision 1.72, D1 E03 audio 4.34, D1 E03 vision 2.37, D1r audio 1.75, D1r vision 1.41, S2 2.30).

**Method check on existing code.** Existing D0/Brier/location and D1r Brier/AP were already recomputed inside each replicate; our corrected code keeps that property for Brier and AP under weighted observations. No point estimate changed; all point recomputations were asserted against the old aggregate outputs (D0/location/S2 tolerance 2e-9 or 1e-8; D1 E03 2e-9) and matched.

## 7. Phase-causal data-access audit

Full per-method tables are in `experiments/S1_stat_audit/data_access.md` for G2 **B0–B8** and G3 **H0–H5** (plus O-fit diagnostic-only and deferred/separate regimes). Summary: **every new method has NO old labelled examples in new-phase training, NO future-phase labelled/unlabelled examples, NO test examples, and NO old-label validation feedback for online training decisions** (model selection on new-class dev only). A naturally repeated multi-label current-phase input carrying both old and new class labels in the stream is **not replay**; storing/re-presenting an old-phase input is replay, and that is NO for every B0–B8/H0–H5 arm. B7 uses current-phase train targets only with no claims, no O-fit and no old-label feedback. O-fit stays diagnostic-only, excluded from primary training; its fit pools have named diagnostic access (future inc1 train positive / label-agnostic all-train negative), no dev/test at fit time and no test inputs. CoW-FC/F+cal calibration buffer and replay ER are deferred/separate named access regimes, not B0–B8/H0–H5.

## 8. Missing vision background-host ID limitation: guard and exact fix steps

Guard implemented: `src/cow/stats/manifest_guard.py` (`invalid_role_rows`, `validate_manifest_rows`, `validate_manifest_csv`) + CLI `experiments/S1_stat_audit/validate_manifests.py`; fails non-zero when any required role source ID is blank (audio: `family_id`, `o_source`, `n_source`, `bg_source`; vision: `family_id`, `kind`, `donor_image`, `target_image`, and `absent_image` for `old_absent` rows). Unit test: `tests/test_stats.py::test_manifest_guard_detects_blank_role_ids`. Run results: audio dev 3040 rows issues 0 (ok=True); vision dev 21703 rows issues 0 (ok=True); audio test 3040 rows issues 0 (ok=True); vision test 21895 rows issues 6840 (ok=False), all {'test|old_absent': {'absent_image': 6840}} — the known G0 caveat that test vision `old_absent` rows have blank `absent_image`. Only manifest CSV metadata was checked; no test image content was opened. The dev split passes; future confirmatory runs should call the guard before training and fail on any blank role ID.

**Documented fix (not executed: requires reading test image/annotation content):** (1) generalize `experiments/E03_phase1_diag/rerecord_absent_hosts.py` to a `--split test` mode using COCO val2017 pools (`streams.vision.splits['test']`), the same `pools_for` / `run_part_b` family seeds and round-robin pool order as `experiments/E01_compositions/build.py`; (2) for each test `old_absent` row reproduce/rerender its absent host and record `absent_image` (the deterministic host ID computed from the test pools/seed); (3) verify the existing test composite files are bitwise unchanged (hashing the test PNG/patches) before writing the manifest column — this step reads test content, which S1 is forbidden to do; (4) write the `absent_image` IDs into `experiments/E01_compositions/vision_families.csv` test rows without regenerating pixels, and rerun `validate_manifests.py --split all` until it exits 0. S1 stops here and leaves the guard in place; no test content or test data was opened/regenerated.

## 9. Deviations / scope notes

- Method choice: multiway Bayesian/pigeonhole source bootstrap (Exp(1) source weights) rather than connected-component cluster bootstrap (giant components make it invalid) or source-disjoint subsampling (would discard most data). This is the procedure documented and simulated as required; no scientific setting (data, splits, preprocessing, metrics, loss, seeds) was changed.
- D1 reporting includes both the full-dev E03 D1 `i_mean/i_max/ii_mean/ii_max` summary and the E03b D1r 500-input summary (Brier/AP/claim fraction/norms); E03b D1r is restricted to the fixed 500-input subset as in the original run, not all dev inputs.
- Corrected CIs use 2,000 replicates, seed 0; existing old CIs are kept verbatim from the authoritative E03b aggregate `-1836_aggregate_d0r` / `-1835_aggregate_d1r`, E03 D1 aggregate `E03_phase1_diag_20261214-0923_aggregate_d1`, and E03b secondary `model_summary.csv`.
- The manifest guard reads test manifest CSV metadata to report the known blank-ID failure; no test audio/image content, predictions or annotations were opened. No GPU used; CPU only.

