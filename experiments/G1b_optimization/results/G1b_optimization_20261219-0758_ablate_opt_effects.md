# G1b per-optimisation effect table
run_id: `G1b_optimization_20261219-0758_ablate`, device: cuda:0 (NVIDIA RTX A6000, physical GPU 6)

| modality | map | variant | p50 ms | p95 ms | p95 ratio | max diff vs original | correctness |
|---|---|---|---:|---:|---:|---:|---|
| vision | F0 | frozen | 7.46 | 7.92 | 1.00 | error:The size of tensor a (4) must match the size of tensor b (768) at non-singleton dimension 1 | CHECK |
| vision | F0 | orig_packed | 62.86 | 64.25 | 8.11 | 0.0 | PASS |
| vision | F0 | fast_merged | 17.82 | 18.71 | 2.37 | 2.175569534301758e-06 | PASS |
| vision | F0 | fast_shared | 129.61 | 131.44 | 16.64 | 1.5497207641601562e-06 | PASS |
| vision | F0 | fast_grouped | 51.82 | 53.65 | 6.77 | 1.8924474716186523e-06 | PASS |
| vision | F0 | fast_hybrid_eager | 21.34 | 23.07 | 2.91 | 1.9371509552001953e-06 | PASS |
| vision | F0 | fast_hybrid_nosdpa | 25.63 | 27.10 | 3.42 | 9.238719940185547e-07 | PASS |
| vision | F0 | opt_hybrid_F0_eager | 25.22 | 26.68 | 3.37 | 1.9371509552001953e-06 | PASS |
| vision | F0 | fast_hybrid_graph | 7.83 | 8.34 | 1.05 | 1.9371509552001953e-06 | PASS |
| vision | F0 | opt_hybrid_ctx_prealloc | 21.77 | 24.09 | 3.04 | 1.9371509552001953e-06 | PASS |
| vision | F0 | opt_hybrid_graph | 8.04 | 8.34 | 1.05 | 1.9371509552001953e-06 | PASS |
| vision | F8_random | frozen | 7.52 | 8.04 | 1.00 | error:The size of tensor a (4) must match the size of tensor b (768) at non-singleton dimension 1 | CHECK |
| vision | F8_random | orig_packed | 63.42 | 65.16 | 8.63 | 0.0 | PASS |
| vision | F8_random | opt_merged | 33.86 | 35.05 | 4.63 | 1.6838312149047852e-06 | PASS |
| vision | F8_random | opt_shared | 129.24 | 133.79 | 17.44 | 1.519918441772461e-06 | PASS |
| vision | F8_random | opt_grouped | 55.26 | 57.58 | 7.52 | 1.6093254089355469e-06 | PASS |
| vision | F8_random | opt_hybrid_eager | 25.11 | 26.51 | 3.42 | 1.9073486328125e-06 | PASS |
| vision | F8_random | opt_hybrid_nosdpa | 38.52 | 40.10 | 5.36 | 9.238719940185547e-07 | PASS |
| vision | F8_random | opt_hybrid_ctx_prealloc | 22.58 | 23.59 | 3.14 | 1.9073486328125e-06 | PASS |
| vision | F8_random | opt_hybrid_graph | 16.60 | 17.05 | 2.26 | 1.9073486328125e-06 | PASS |
| audio | F0 | frozen | 21.49 | 25.34 | 1.00 | error:The size of tensor a (4) must match the size of tensor b (768) at non-singleton dimension 1 | CHECK |
| audio | F0 | orig_packed | 99.16 | 101.41 | 4.37 | 0.0 | PASS |
| audio | F0 | fast_merged | 23.74 | 24.79 | 1.07 | 8.195638656616211e-08 | PASS |
| audio | F0 | fast_shared | 134.80 | 139.37 | 5.94 | 1.0803341865539551e-07 | PASS |
| audio | F0 | fast_grouped | 57.93 | 61.10 | 2.65 | 1.043081283569336e-07 | PASS |
| audio | F0 | fast_hybrid_eager | 27.38 | 28.38 | 1.23 | 8.568167686462402e-08 | PASS |
| audio | F0 | fast_hybrid_nosdpa | 32.56 | 33.60 | 1.45 | 5.21540641784668e-08 | PASS |
| audio | F0 | opt_hybrid_F0_eager | 31.35 | 32.56 | 1.39 | 7.82310962677002e-08 | PASS |
| audio | F0 | fast_hybrid_graph | 17.01 | 17.69 | 0.77 | 8.568167686462402e-08 | PASS |
| audio | F0 | opt_hybrid_ctx_prealloc | 27.42 | 29.10 | 1.25 | 7.82310962677002e-08 | PASS |
| audio | F0 | opt_hybrid_graph | 15.85 | 16.29 | 0.70 | 7.82310962677002e-08 | PASS |
| audio | F8_random | frozen | 19.95 | 24.33 | 1.00 | error:The size of tensor a (4) must match the size of tensor b (768) at non-singleton dimension 1 | CHECK |
| audio | F8_random | orig_packed | 99.72 | 103.81 | 4.48 | 0.0 | PASS |
| audio | F8_random | opt_merged | 44.20 | 46.72 | 1.96 | 9.313225746154785e-08 | PASS |
| audio | F8_random | opt_shared | 140.12 | 142.74 | 6.19 | 9.313225746154785e-08 | PASS |
| audio | F8_random | opt_grouped | 65.84 | 67.85 | 2.92 | 1.2665987014770508e-07 | PASS |
| audio | F8_random | opt_hybrid_eager | 35.55 | 37.41 | 1.60 | 8.195638656616211e-08 | PASS |
| audio | F8_random | opt_hybrid_nosdpa | 59.44 | 61.82 | 2.62 | 6.332993507385254e-08 | PASS |
| audio | F8_random | opt_hybrid_ctx_prealloc | 31.48 | 34.48 | 1.42 | 8.195638656616211e-08 | PASS |
| audio | F8_random | opt_hybrid_graph | 24.98 | 25.94 | 1.11 | 8.195638656616211e-08 | PASS |
