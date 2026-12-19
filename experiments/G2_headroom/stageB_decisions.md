# G2 Stage B decisions (Claude, 2026-12-19), answering cost_projection.md open issues
1. Retention: packed path is the primary retention check (bitwise on audio, at the fp32 P=1 noise floor on vision). The versioned dense-mask reference differs by fp32 softmax-reduction noise (<=1.8e-4 audio B8; fp64 <=7.8e-7); NOT a read-rule violation. No shared-file change. Stage B re-checks retention on the FULL-run checkpoints (not smoke ones); E03c (separate) quantifies A-vs-D at fp64/fp32. Tolerance in reports: fp64 <=1e-9 where run in fp64; fp32 compared with the A-vs-A noise floor.
2. B3 matched capacity (m=16, +6.7% vision / +12.2% audio trainable params vs B6) accepted (<=15%); record in the report.
3. Audio random-F schedule includes 32 (mechanism point), vision {0..16}: accepted.
4. B0 uses the phase-1 Variant-A pooled features (same starting checkpoint for all arms): accepted; note the audio Variant-B checkpoint is unused.
5. B7 details accepted. Exact-vs-proxy target correlation is low on the one sample (0.21 vision, -0.05 audio): REPORT it; no tuning to improve it.
Stage B run list (guard not tight: projected 7.7 GPU-h of 40):
 Vision: B0, B1, B2, B8, B3(m=16), B4(F=16), B6 random schedule (evaluate F=8,16), B6 fixed-F=16 and fixed-F=8 (matched-state comparisons), B7 (evaluate F=8,16).
 Audio: B0, B1, B2, B8, B6 random schedule (evaluate F=8,16,32), B6 fixed-F=16, B3, B4, B7.
 B5 = equivalence check only (no training).
Seed 0 only. GPUs: physical 0 and 4 (leave 6 for G1b timing, keep others idle).
