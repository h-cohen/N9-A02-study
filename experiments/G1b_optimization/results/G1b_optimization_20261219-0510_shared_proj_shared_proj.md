# G1b shared projections & memory
run_id: `G1b_optimization_20261219-0510_shared_proj`, device: cuda:0 (NVIDIA RTX A6000, physical GPU 6)

## Memory (F=0, full input)
| modality | representation | deploy_total MB | plan buffers MB | activation (analytic) MB | temp workspace (analytic) MB | peak delta MB | peak total MB |
|---|---|---:|---:|---:|---:|---:|---:|
| vision | frozen | 410.38 | 0.00 | 4.85 | 0.00 | 7.57 | 4806.49 |
| vision | A_original | 1785.12 | 1698.77 | 8.02 | 3.12 | 12.21 | 6509.81 |
| vision | A_merged | 1785.12 | 1801.43 | 8.02 | 3.12 | 15.32 | 6628.25 |
| vision | B_shared | 430.59 | 102.74 | 8.02 | 3.12 | 15.32 | 4916.97 |
| vision | C_grouped | 430.59 | 102.74 | 8.02 | 3.12 | 15.32 | 4916.97 |
| vision | hybrid | 429.71 | 612.35 | 8.02 | 3.12 | 15.32 | 5430.25 |
| audio | frozen | 361.25 | 0.00 | 19.43 | 0.00 | 57.26 | 4830.38 |
| audio | A_original | 1735.99 | 1698.69 | 27.23 | 15.02 | 61.32 | 6533.14 |
| audio | A_merged | 1735.99 | 1801.43 | 27.23 | 15.02 | 78.09 | 6665.23 |
| audio | B_shared | 381.46 | 102.74 | 27.23 | 15.02 | 76.41 | 4952.28 |
| audio | C_grouped | 381.46 | 102.74 | 27.23 | 15.02 | 76.41 | 4952.28 |
| audio | hybrid | 380.57 | 612.35 | 27.23 | 15.02 | 76.63 | 5463.16 |

## Latency (p95 ms, ratio vs same-block frozen p95)
| modality | map | arm | p50 | p95 | p95 ratio |
|---|---|---|---:|---:|---:|
| vision | F0 | frozen | 6.85 | 7.26 | 1.00 |
| vision | F0 | A_original | 58.72 | 60.00 | 8.27 |
| vision | F0 | A_merged | 126.86 | 128.70 | 17.74 |
| vision | F0 | B_shared | 126.93 | 128.65 | 17.73 |
| vision | F0 | C_grouped | 127.06 | 128.65 | 17.73 |
| vision | F0 | hybrid | 22.92 | 23.48 | 3.24 |
| vision | F0 | fast_reg_hybrid | 17.32 | 17.69 | 2.44 |
| vision | random_F8 | frozen | 7.05 | 9.24 | 1.00 |
| vision | random_F8 | A_original | 61.31 | 69.23 | 7.49 |
| vision | random_F8 | A_merged | 125.05 | 145.66 | 15.76 |
| vision | random_F8 | B_shared | 125.36 | 144.66 | 15.66 |
| vision | random_F8 | C_grouped | 125.79 | 181.45 | 19.64 |
| vision | random_F8 | hybrid | 24.20 | 34.88 | 3.77 |
| audio | F0 | frozen | 19.92 | 20.73 | 1.00 |
| audio | F0 | A_original | 93.66 | 95.66 | 4.61 |
| audio | F0 | A_merged | 132.29 | 135.02 | 6.51 |
| audio | F0 | B_shared | 132.34 | 135.42 | 6.53 |
| audio | F0 | C_grouped | 132.37 | 135.42 | 6.53 |
| audio | F0 | hybrid | 28.66 | 29.49 | 1.42 |
| audio | F0 | fast_reg_hybrid | 23.40 | 24.06 | 1.16 |
| audio | random_F8 | frozen | 20.02 | 20.43 | 1.00 |
| audio | random_F8 | A_original | 95.51 | 95.92 | 4.70 |
| audio | random_F8 | A_merged | 134.34 | 134.89 | 6.60 |
| audio | random_F8 | B_shared | 134.40 | 135.14 | 6.61 |
| audio | random_F8 | C_grouped | 134.41 | 135.21 | 6.62 |
| audio | random_F8 | hybrid | 33.86 | 34.17 | 1.67 |
