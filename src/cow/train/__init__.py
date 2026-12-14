"""Phase-1 training for E03_phase1_diag (spec §5.2 / E03 Method).

Variant A: frozen backbone + phase-1 LoRA (rank 16) + register r_1 + per-class
2-layer heads on the register output (register head mode), trained through the
E02 versioned forward pass.  Variant B: frozen backbone, no LoRA/register,
per-class heads on mean-pooled final patch states (pool head mode).
"""
