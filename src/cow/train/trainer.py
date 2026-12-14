"""Training loop for E03 phase-1 (variants A and B).

BCE on base-class labels; AdamW (LoRA lr 1e-4, heads/register lr 1e-3, weight
decay 1e-2); cosine schedule with a 1-epoch warm-up; batch 32 (Z defaults);
bf16 autocast on the plain forward (front end and head in fp32).  Checkpoint
selection on dev mAP (macro over base classes).  Records dev mAP per epoch, best
epoch, wall time per epoch and peak memory.

Inputs come either from the preprocessed caches via a ``cache.BatchSource``
(vision uint8 memmap / audio 16 kHz cache + a DataLoader with workers) or, when
no cache is available, from the synchronous per-item loaders.  Both paths yield
the same batches in the same order (the shuffle and the audio crop offsets are
drawn in the main process), so numerics are unchanged.

Progress is written to the run log: one line per epoch (loss, dev mAP, wall)
and one line every ``LOG_EVERY`` batches (batch i/N, s/batch).

Variant B's frozen pooled features are computed once per run and reused for
every epoch (spec: they may be cached and reused across seeds).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from cow.train.metrics import macro_map
from cow.train.model import (
    Phase1CowModel,
    Phase1FrozenModel,
    frozen_pooled_features,
    plain_forward,
)

LOG_EVERY = 200


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _build_model(bb, variant: str, num_classes: int, rank: int, seed: int):
    if variant == "A":
        return Phase1CowModel(bb, num_classes, rank=rank, seed=seed)
    return Phase1FrozenModel(bb, num_classes, seed=seed)


def _param_groups(model, cfg):
    lr_lora = cfg["lr_lora"]
    lr_head = cfg["lr_head"]
    wd = cfg["weight_decay"]
    if isinstance(model, Phase1CowModel):
        lora_params = [*model.lora_A.parameters(), *model.lora_B.parameters()]
        head_params = [*model.head.parameters(), model.register]
        return [
            {"params": lora_params, "lr": lr_lora, "weight_decay": wd},
            {"params": head_params, "lr": lr_head, "weight_decay": wd},
        ]
    return [{"params": model.head.parameters(), "lr": lr_head, "weight_decay": wd}]


def _make_scheduler(optimizer, epochs: int, steps_per_epoch: int):
    warmup = steps_per_epoch
    total = epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _amp_ctx(device, enabled=True):
    """bf16 autocast for the plain training forward on CUDA; fp32 on CPU.

    The front end runs in fp32 outside this context and the per-class head runs
    in fp32 (``plain_forward``), so only the transformer blocks are bf16.
    """
    kind = torch.device(device).type if not isinstance(device, torch.device) else device.type
    return torch.autocast(device_type=kind, dtype=torch.bfloat16,
                          enabled=bool(enabled) and kind == "cuda")


def _pooled_features(bb, items, loader, device):
    """Frozen mean-pooled final patch states for every item (``[N, d]``)."""
    feats = []
    with torch.no_grad():
        for k, _ in items:
            raw = loader(k).unsqueeze(0).to(device)
            feats.append(frozen_pooled_features(bb, raw)[0])
    return torch.stack(feats).to(device)


def _model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _evaluate(model, bb, items, load_input, n_tokens, device, variant,
              load_dev_input=None, pooled=None, amp=True, source=None,
              ids_out=None):
    """Return ``(scores [N,C], labels [N,C])`` for dev mAP.

    Identical feature path to training: the front end runs in fp32 outside the
    bf16 autocast, then the plain forward runs under autocast.

    ``source`` MUST be a source built on the dev items (``cache.*Source`` with
    the dev list); ``items`` is the dev item list and is used by the
    synchronous path.  ``ids_out`` (list) collects the evaluated item ids.
    """
    model.eval()
    scores, labels = [], []
    if source is not None:
        expect = [k for k, _ in items]
        got = source.dev_ids()
        assert got == expect, (
            f"dev evaluation source holds {len(got)} items that are not the "
            f"{len(expect)} dev items in order (first mismatch at "
            f"{next((i for i, (a, b) in enumerate(zip(got, expect)) if a != b), 'len')})")
        if ids_out is not None:
            ids_out.extend(got)
    if variant == "A" and source is not None:
        with torch.no_grad():
            for raw, lab in source.dev():
                raw = raw.to(device, non_blocking=True)
                with torch.no_grad():
                    h0 = bb.front_end(raw)[0].float()
                with _amp_ctx(device, amp):
                    logits = plain_forward(bb, model._params(), raw, h0=h0)
                scores.append(logits.detach().float().cpu().numpy())
                labels.append(lab.numpy())
        model.train()
        return np.concatenate(scores), np.concatenate(labels)

    loader = load_dev_input if load_dev_input is not None else load_input
    with torch.no_grad():
        for i in range(0, len(items), 32):
            batch = items[i:i + 32]
            lab = torch.stack([torch.from_numpy(v) for _, v in batch])
            if variant == "A":
                raw = torch.stack([loader(k) for k, _ in batch]).to(device)
                with torch.no_grad():
                    h0 = bb.front_end(raw)[0].float()   # fp32, as in training
                with _amp_ctx(device, amp):
                    logits = plain_forward(bb, model._params(), raw, h0=h0)
            else:
                logits = model(pooled[i:i + 32])
            scores.append(logits.detach().float().cpu().numpy())
            labels.append(lab.numpy())
    model.train()
    return np.concatenate(scores), np.concatenate(labels)


def _train_step(bb, model, variant, raw, idx_t, lab, optimizer, loss_fn, device, amp,
                train_pooled):
    """One optimizer step; returns the loss value."""
    optimizer.zero_grad(set_to_none=True)
    if variant == "A":
        raw = raw.to(device, non_blocking=True)
        with torch.no_grad():
            h0 = bb.front_end(raw)[0].float()   # front end in fp32
        with _amp_ctx(device, amp):
            logits = plain_forward(bb, model._params(), raw, h0=h0)
    else:
        lab = lab.to(device, non_blocking=True)
        with _amp_ctx(device, amp):
            logits = model(train_pooled[idx_t])
    loss = loss_fn(logits.float(), lab.to(device))
    loss.backward()
    optimizer.step()
    return float(loss.detach().item())


def train(cfg: dict) -> dict:
    """Run phase-1 training; return a metrics dict (dev mAP per epoch, best, ...)."""
    bb = cfg["bb"]
    device = cfg["device"]
    variant = cfg["variant"]
    seed = cfg["seed"]
    source = cfg.get("source")            # train batches: cache source or None
    dev_source = cfg.get("dev_source")    # dev batches: cache source on dev items
    _seed_all(seed)

    train_items = cfg["train_items"]
    dev_items = cfg["dev_items"]
    load_input = cfg["load_input"]
    load_dev_input = cfg.get("load_dev_input")
    num_classes = cfg["num_classes"]
    n_tokens = cfg["n_tokens"]
    epochs = cfg["epochs"]
    batch_size = cfg["batch_size"]
    tag = cfg.get("run_id", "")

    def log(msg):
        print(f"[{tag}] {msg}", flush=True)

    model = _build_model(bb, variant, num_classes, cfg["rank"], seed)
    bb.model.to(device)          # built on CPU (register init), now on device
    model.to(device)
    optimizer = torch.optim.AdamW(_param_groups(model, cfg))
    loss_fn = nn.BCEWithLogitsLoss()

    train_pooled = dev_pooled = None
    if variant == "B":
        train_pooled = _pooled_features(bb, train_items, load_input, device)
        dev_pooled = _pooled_features(bb, dev_items,
                                      load_dev_input or load_input, device)

    steps_per_epoch = max(1, math.ceil(len(train_items) / batch_size))
    scheduler = _make_scheduler(optimizer, epochs, steps_per_epoch)

    rng = np.random.default_rng(seed)
    amp = bool(cfg.get("amp", True))
    use_source = variant == "A" and source is not None
    dev_map_per_epoch = []
    train_loss_per_epoch = []
    wall_per_epoch = []
    best_map = -1.0
    best_epoch = -1
    best_state = None

    if cfg.get("smoke"):
        epochs = 1  # smoke: 1 epoch

    log(f"start variant={variant} epochs={epochs} steps/epoch={steps_per_epoch} "
        f"inputs={'cache:' + source.kind if use_source else 'synchronous'}")

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        total_loss = 0.0
        n_batches = 0

        if use_source:
            it = (source.epoch(order, rng=rng) if source.kind == "audio"
                  else source.epoch(order))
            for k, (raw, lab) in enumerate(it):
                idx_t = None
                total_loss += _train_step(bb, model, variant, raw, idx_t, lab,
                                          optimizer, loss_fn, device, amp, train_pooled)
                scheduler.step()
                n_batches += 1
                if n_batches % LOG_EVERY == 0:
                    log(f"epoch {epoch + 1}/{epochs} batch {n_batches}/"
                        f"{steps_per_epoch} {time.time() - t0:.0f}s "
                        f"{(time.time() - t0) / n_batches:.3f} s/batch "
                        f"loss {total_loss / n_batches:.4f}")
        else:
            for i in range(0, len(order), batch_size):
                idxs = order[i:i + batch_size]
                idx_t = torch.as_tensor(idxs, device=device, dtype=torch.long)
                batch = [train_items[j] for j in idxs]
                lab = torch.stack([torch.from_numpy(v) for _, v in batch])
                if variant == "A":
                    raw = torch.stack([load_input(k) for k, _ in batch])
                else:
                    raw = None
                total_loss += _train_step(bb, model, variant, raw, idx_t, lab,
                                          optimizer, loss_fn, device, amp, train_pooled)
                scheduler.step()
                n_batches += 1
                if n_batches % LOG_EVERY == 0:
                    log(f"epoch {epoch + 1}/{epochs} batch {n_batches}/"
                        f"{steps_per_epoch} {time.time() - t0:.0f}s "
                        f"{(time.time() - t0) / n_batches:.3f} s/batch "
                        f"loss {total_loss / n_batches:.4f}")

        wall_per_epoch.append(time.time() - t0)
        train_loss_per_epoch.append(total_loss / max(1, n_batches))

        scores, labels = _evaluate(model, bb, dev_items, load_input, n_tokens,
                                   device, variant,
                                   load_dev_input=load_dev_input,
                                   pooled=dev_pooled, amp=amp,
                                   source=dev_source)
        dev_map = macro_map(scores, labels)
        dev_map_per_epoch.append(dev_map)
        if np.isfinite(dev_map) and dev_map > best_map:
            best_map = dev_map
            best_epoch = epoch
            best_state = _model_state(model)
        log(f"epoch {epoch + 1}/{epochs} done loss {train_loss_per_epoch[-1]:.4f} "
            f"dev_mAP {dev_map:.4f} wall {wall_per_epoch[-1]:.1f}s "
            f"best {best_map:.4f}@{best_epoch + 1}")

    last_state = _model_state(model)
    peak_mem = 0
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        peak_mem = int(torch.cuda.max_memory_allocated(device))

    return {
        "dev_map_per_epoch": dev_map_per_epoch,
        "train_loss_per_epoch": train_loss_per_epoch,
        "best_dev_map": best_map,
        "best_epoch": best_epoch,
        "wall_per_epoch_s": wall_per_epoch,
        "peak_memory_bytes": peak_mem,
        "train_loss_last": train_loss_per_epoch[-1] if train_loss_per_epoch else 0.0,
        "model": model,
        "best_state": best_state,
        "last_state": last_state,
        "steps_per_epoch": steps_per_epoch,
        "precision": ("bf16 autocast (transformer), fp32 front end + head"
                      if amp and torch.device(device).type == "cuda" else "fp32"),
        "input_source": source.kind if use_source else "synchronous",
    }
