# G1b kernel profile — ranked bottleneck table
run_id: `G1b_optimization_20261219-0509_profile`, device: cuda:0 (NVIDIA RTX A6000, physical GPU 6)

## vision

### frozen (wall 46.55 ms, GPU busy 3.61 ms, idle 42.94 ms, 151 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| frozen_layer | 144 | 3.531 | 144 | 1.038 |
| front_end | 5 | 0.070 | 5 | 0.078 |
| final_norm | 2 | 0.009 | 2 | 0.013 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=2.75, attention_kernels=0.46, elementwise_bias_residual=0.18, layernorm=0.12, copy_memcpy=0.10

### packed_zero_fork (wall 167.28 ms, GPU busy 9.85 ms, idle 157.43 ms, 1788 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| qkv_proj | 468 | 2.430 | 468 | 2.673 |
| fc1 | 60 | 1.821 | 60 | 0.499 |
| fc2 | 60 | 1.703 | 60 | 0.494 |
| out_proj | 156 | 0.827 | 156 | 0.899 |
| reg_attention_gather | 192 | 0.662 | 192 | 1.511 |
| patch_attention_out | 24 | 0.376 | 24 | 0.193 |
| policy | 188 | 0.312 | 188 | 1.143 |
| reg_attention_scores | 144 | 0.236 | 144 | 1.021 |
| patch_attention_gather | 60 | 0.203 | 60 | 0.424 |
| patch_attention_scores | 36 | 0.194 | 36 | 0.262 |
| pack_meta | 104 | 0.191 | 104 | 0.642 |
| reg_attention_out | 48 | 0.131 | 48 | 0.431 |
| unattributed | 72 | 0.127 | 72 | 0.576 |
| reg_attention_softmax | 48 | 0.097 | 48 | 0.415 |
| heads | 30 | 0.097 | 30 | 0.216 |
| patch_attention_softmax | 12 | 0.074 | 12 | 0.103 |
| front_end | 5 | 0.071 | 5 | 0.048 |
| act | 12 | 0.070 | 12 | 0.101 |
| mlp_norm | 12 | 0.061 | 12 | 0.105 |
| residual | 24 | 0.060 | 24 | 0.201 |
| attn_norm | 12 | 0.058 | 12 | 0.099 |
| state_init | 20 | 0.041 | 20 | 0.117 |
| final_norm | 1 | 0.005 | 1 | 0.008 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=7.04, elementwise_bias_residual=1.07, gather_index_mask=0.69, copy_memcpy=0.45, other=0.31, softmax=0.17, layernorm=0.12

### packed_random_F8 (wall 175.26 ms, GPU busy 11.48 ms, idle 163.77 ms, 1807 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| qkv_proj | 324 | 2.709 | 324 | 1.979 |
| fc1 | 60 | 2.089 | 60 | 0.443 |
| fc2 | 108 | 2.082 | 108 | 0.663 |
| patch_attention_gather | 300 | 0.998 | 300 | 2.035 |
| out_proj | 108 | 0.920 | 108 | 0.697 |
| patch_attention_out | 120 | 0.667 | 120 | 0.933 |
| patch_attention_scores | 180 | 0.527 | 180 | 1.240 |
| policy | 195 | 0.333 | 195 | 1.132 |
| unattributed | 120 | 0.270 | 120 | 0.826 |
| pack_meta | 116 | 0.209 | 116 | 0.657 |
| patch_attention_softmax | 60 | 0.180 | 60 | 0.499 |
| heads | 30 | 0.096 | 30 | 0.224 |
| residual | 24 | 0.090 | 24 | 0.204 |
| act | 12 | 0.076 | 12 | 0.117 |
| front_end | 5 | 0.071 | 5 | 0.044 |
| mlp_norm | 12 | 0.061 | 12 | 0.105 |
| attn_norm | 12 | 0.057 | 12 | 0.096 |
| state_init | 20 | 0.042 | 20 | 0.111 |
| final_norm | 1 | 0.005 | 1 | 0.008 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=8.34, elementwise_bias_residual=1.44, gather_index_mask=0.73, copy_memcpy=0.64, softmax=0.18, layernorm=0.12, other=0.03

### packed_clustered_F16 (wall 195.57 ms, GPU busy 13.07 ms, idle 182.50 ms, 1855 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| qkv_proj | 324 | 2.635 | 324 | 1.962 |
| fc1 | 108 | 2.198 | 108 | 0.750 |
| fc2 | 108 | 2.161 | 108 | 0.680 |
| patch_attention_out | 120 | 1.737 | 120 | 0.940 |
| patch_attention_gather | 300 | 1.021 | 300 | 2.076 |
| out_proj | 108 | 0.892 | 108 | 0.679 |
| patch_attention_scores | 180 | 0.879 | 180 | 1.342 |
| policy | 195 | 0.336 | 195 | 1.161 |
| unattributed | 120 | 0.284 | 120 | 0.883 |
| pack_meta | 116 | 0.209 | 116 | 0.948 |
| patch_attention_softmax | 60 | 0.185 | 60 | 0.523 |
| residual | 24 | 0.097 | 24 | 0.211 |
| heads | 30 | 0.097 | 30 | 0.222 |
| act | 12 | 0.096 | 12 | 0.109 |
| front_end | 5 | 0.072 | 5 | 1.266 |
| mlp_norm | 12 | 0.063 | 12 | 0.097 |
| attn_norm | 12 | 0.060 | 12 | 0.122 |
| state_init | 20 | 0.044 | 20 | 0.237 |
| final_norm | 1 | 0.005 | 1 | 0.011 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=9.63, elementwise_bias_residual=1.69, gather_index_mask=0.75, copy_memcpy=0.65, softmax=0.19, layernorm=0.13, other=0.03

## audio

### frozen (wall 43.71 ms, GPU busy 13.59 ms, idle 30.13 ms, 673 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| frozen_layers | 422 | 11.153 | 422 | 2.651 |
| front_end | 249 | 2.424 | 249 | 1.453 |
| unattributed | 2 | 0.008 | 0 | 0.000 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=7.28, elementwise_bias_residual=3.41, other=1.92, softmax=0.50, copy_memcpy=0.30, layernorm=0.14, gather_index_mask=0.03

### packed_zero_fork (wall 297.35 ms, GPU busy 27.01 ms, idle 270.34 ms, 4337 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| patch_attention_bias_mask | 420 | 5.022 | 420 | 2.473 |
| qkv_proj | 468 | 3.215 | 468 | 2.529 |
| reg_attention_bias_mask | 1680 | 3.211 | 1680 | 9.674 |
| fc2 | 60 | 2.577 | 60 | 0.494 |
| fc1 | 60 | 2.505 | 60 | 0.479 |
| front_end | 249 | 2.444 | 249 | 1.607 |
| patch_attention_scores | 72 | 1.933 | 72 | 0.472 |
| out_proj | 156 | 1.079 | 156 | 1.024 |
| reg_attention_gather | 192 | 0.945 | 192 | 1.400 |
| patch_attention_out | 24 | 0.832 | 24 | 0.187 |
| reg_attention_scores | 288 | 0.713 | 288 | 1.839 |
| patch_attention_softmax | 12 | 0.515 | 12 | 0.093 |
| policy | 188 | 0.359 | 188 | 1.146 |
| patch_attention_gather | 60 | 0.333 | 60 | 0.406 |
| pack_meta | 104 | 0.209 | 104 | 0.593 |
| reg_attention_out | 48 | 0.207 | 48 | 0.423 |
| act | 12 | 0.181 | 12 | 0.104 |
| residual | 48 | 0.178 | 48 | 0.338 |
| reg_attention_softmax | 48 | 0.141 | 48 | 0.363 |
| unattributed | 74 | 0.136 | 72 | 0.575 |
| heads | 30 | 0.098 | 30 | 0.266 |
| attn_norm | 12 | 0.068 | 12 | 0.096 |
| mlp_norm | 12 | 0.064 | 12 | 0.105 |
| state_init | 20 | 0.044 | 20 | 0.109 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=11.22, elementwise_bias_residual=10.05, other=2.23, gather_index_mask=1.53, copy_memcpy=1.19, softmax=0.66, layernorm=0.14

### packed_random_F8 (wall 304.24 ms, GPU busy 29.15 ms, idle 275.09 ms, 4356 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| patch_attention_bias_mask | 2100 | 8.306 | 2100 | 12.639 |
| qkv_proj | 324 | 3.540 | 324 | 2.000 |
| patch_attention_scores | 360 | 2.952 | 360 | 2.454 |
| fc2 | 108 | 2.943 | 108 | 0.697 |
| fc1 | 60 | 2.786 | 60 | 0.451 |
| front_end | 249 | 2.384 | 249 | 2.458 |
| patch_attention_gather | 300 | 1.429 | 300 | 2.152 |
| patch_attention_out | 120 | 1.346 | 120 | 0.970 |
| out_proj | 108 | 1.181 | 108 | 0.673 |
| patch_attention_softmax | 60 | 0.664 | 60 | 0.461 |
| policy | 195 | 0.390 | 195 | 1.236 |
| unattributed | 122 | 0.299 | 120 | 0.888 |
| pack_meta | 116 | 0.231 | 116 | 0.742 |
| residual | 48 | 0.214 | 48 | 0.336 |
| act | 12 | 0.204 | 12 | 0.105 |
| heads | 30 | 0.098 | 30 | 0.234 |
| attn_norm | 12 | 0.071 | 12 | 0.097 |
| mlp_norm | 12 | 0.068 | 12 | 0.100 |
| state_init | 20 | 0.046 | 20 | 0.126 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=12.88, elementwise_bias_residual=10.56, other=1.94, gather_index_mask=1.58, copy_memcpy=1.38, softmax=0.66, layernorm=0.15

### packed_clustered_F16 (wall 304.16 ms, GPU busy 32.11 ms, idle 272.06 ms, 4404 kernels)

| component (all layers) | kernels | GPU ms | launch calls | launch ms |
|---|---:|---:|---:|---:|
| patch_attention_bias_mask | 2100 | 8.363 | 2100 | 12.124 |
| patch_attention_out | 120 | 3.801 | 120 | 0.958 |
| qkv_proj | 324 | 3.450 | 324 | 1.976 |
| patch_attention_scores | 360 | 3.172 | 360 | 2.463 |
| fc2 | 108 | 3.004 | 108 | 0.658 |
| fc1 | 108 | 2.900 | 108 | 0.654 |
| front_end | 249 | 2.446 | 249 | 2.398 |
| patch_attention_gather | 300 | 1.454 | 300 | 2.044 |
| out_proj | 108 | 1.153 | 108 | 0.683 |
| patch_attention_softmax | 60 | 0.672 | 60 | 0.469 |
| policy | 195 | 0.393 | 195 | 1.202 |
| unattributed | 122 | 0.302 | 120 | 0.871 |
| act | 12 | 0.246 | 12 | 0.104 |
| residual | 48 | 0.236 | 48 | 0.338 |
| pack_meta | 116 | 0.231 | 116 | 0.707 |
| heads | 30 | 0.098 | 30 | 0.220 |
| attn_norm | 12 | 0.072 | 12 | 0.099 |
| mlp_norm | 12 | 0.069 | 12 | 0.100 |
| state_init | 20 | 0.046 | 20 | 0.122 |

Kernel categories (GPU ms): gemm_qkv_out_mlp=15.43, elementwise_bias_residual=10.90, other=1.96, gather_index_mask=1.61, copy_memcpy=1.38, softmax=0.67, layernorm=0.15
