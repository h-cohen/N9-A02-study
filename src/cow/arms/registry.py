"""G2 arm registry and per-stream defaults (v2.5 §5-6)."""

from __future__ import annotations

ARM_IDS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]

ARM_INFO = {
    # mode: pooled | zero | memory | append | cow | full
    "B0": {"mode": "pooled", "lora": False, "register": False,
           "memory": False, "policy": False, "cow": False,
           "desc": "frozen pooled head on frozen phase-1 features"},
    "B1": {"mode": "zero", "lora": False, "register": True,
           "memory": False, "policy": False, "cow": False,
           "desc": "register only (frozen projections + phase-2 register + head)"},
    "B2": {"mode": "zero", "lora": True, "register": True,
           "memory": False, "policy": False, "cow": True,
           "desc": "register + phase-2 LoRA, zero forks"},
    "B3": {"mode": "memory", "lora": True, "register": True,
           "memory": True, "policy": False, "cow": False,
           "desc": "protected learnable memory tokens (Sandler et al. 2022), matched capacity"},
    "B4": {"mode": "append", "lora": True, "register": True,
           "memory": False, "policy": False, "cow": False,
           "desc": "appended patch copies at the CoW positions (base+private keys)"},
    "B5": {"mode": "cow", "lora": True, "register": True,
           "memory": False, "policy": False, "cow": True,
           "desc": "independent sparse replacement (= B6 fixed-latest at phase 2; not retrained)"},
    "B6": {"mode": "cow", "lora": True, "register": True,
           "memory": False, "policy": False, "cow": True,
           "desc": "CoW-F random allocation"},
    "B7": {"mode": "cow", "lora": True, "register": True,
           "memory": False, "policy": True, "cow": True,
           "desc": "CoW-F learned allocation (policy)"},
    "B8": {"mode": "full", "lora": True, "register": True,
           "memory": False, "policy": False, "cow": True,
           "desc": "full private adaptation (practical reference, not upper bound)"},
}

MIN_AUDIO_ARMS = ["B0", "B1", "B2", "B6", "B8"]
VISION_ARMS = ["B0", "B1", "B2", "B3", "B4", "B6", "B7", "B8"]  # B5 aliases B6

STREAM_DEFAULTS = {
    "vision": {
        "epochs": 15, "batch_size": 32, "budgets": [0, 1, 2, 4, 8, 16],
        "eval_F": [8, 16], "selection_F": 16, "grid_shape": [14, 14],
        "n_tokens": 196, "n_new_classes": 10,
        "phase1_ckpt": "/data/hadar/n9-cow/ckpt/E03/"
                       "E03_phase1_diag_20261211-2011_visionA_s0/best.pt",
        "phase1_run_id": "E03_phase1_diag_20261211-2011_visionA_s0",
    },
    "audio": {
        "epochs": 20, "batch_size": 32, "budgets": [0, 1, 2, 4, 8, 16, 32],
        "eval_F": [8, 16, 32], "selection_F": 16, "grid_shape": [62, 8],
        "n_tokens": 496, "n_new_classes": 5,
        "phase1_ckpt": "/data/hadar/n9-cow/ckpt/E03/"
                       "E03_phase1_diag_20261214-0051_audioA_s0/best.pt",
        "phase1_run_id": "E03_phase1_diag_20261214-0051_audioA_s0",
    },
}

# Shared training defaults (v2.3 §3.2 / Z5; G2 spec).
COMMON_DEFAULTS = {
    "rank": 16, "lr_lora": 1e-4, "lr_head": 1e-3, "lr_memory": 1e-3,
    "weight_decay": 1e-2, "warmup_epochs_scheduler": 1,
    "warmup_frac": 0.4, "seed": 0, "amp": True,
    "memory_tokens": 16,          # B3 matched to F=16 (extra live states)
    "policy_hidden": 128, "policy_epochs": 10, "policy_lr": 1e-3,
    "policy_exploration": 0.2, "policy_target_frac": 0.2,
    "policy_exact_inputs": 16, "policy_exact_patches": 32,
    "reason": "v2.3 P1/Z5 defaults; F budgets per stream",
}


def arm_info(arm: str) -> dict:
    if arm not in ARM_INFO:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
    return dict(ARM_INFO[arm])


def stream_config(stream: str, arm: str, **overrides) -> dict:
    if stream not in STREAM_DEFAULTS:
        raise ValueError(f"unknown stream {stream!r}")
    cfg = dict(COMMON_DEFAULTS)
    cfg.update(STREAM_DEFAULTS[stream])
    cfg.update({"arm": arm, "stream": stream, "exp_id": "G2_headroom"})
    cfg.update(arm_info(arm))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg
