from importlib import import_module
import numpy as np
import torch
import torch.nn as nn

_section_01 = import_module('01setup')
DEVICE = _section_01.DEVICE


# ## 10. Training
# - Targets: one separation score per route family (vertical, break, short), shape (players, 3).
# - Loss: balanced masked MSE. Each family counts equally, and only observed targets count.
# - Early stopping uses a validation set carved out of the TRAINING players, never the test fold.


# ---------- target scaling (fit on training players only) ----------

def fit_target_scaler(y, mask, train):
    """Mean and std of each family's target, computed from training players that have that target."""
    mean = np.zeros(y.shape[1])
    std = np.ones(y.shape[1])
    for f in range(y.shape[1]):
        seen = train[mask[train, f]]          # training players with a target for family f
        if len(seen) < 2:
            raise ValueError(f"Not enough training targets for family {f}")
        mean[f] = y[seen, f].mean()
        std[f] = max(y[seen, f].std(), 1e-6)  # avoid dividing by zero
    return mean, std


def scale_targets(y, mask, mean, std):
    """Z-score the targets. Missing targets become 0 (the mask keeps them out of the loss)."""
    return np.where(mask, (y - mean) / std, 0).astype(np.float32)


def unscale_targets(z, mean, std):
    """Turn model predictions back into original separation units."""
    return z * std + mean


# ---------- loss ----------

def balanced_masked_mse(pred, y, ym, w=None):
    """Mean squared error over observed targets, averaged per family so each family counts equally.
    ym: 1 where a target exists, 0 where it is missing.
    w:  optional per-cell weights (for example sqrt of route count); None means all equal.
    Returns None if the batch has no observed targets."""
    m = ym if w is None else ym * w
    total = m.sum(dim=0)                       # total weight per family
    seen = total > 0
    if not seen.any():
        return None
    per_family = (((pred - y) ** 2) * m).sum(dim=0) / total.clamp(min=1e-8)
    return per_family[seen].mean()


# ---------- helpers ----------

def to_dev(b):
    return {k: v.to(DEVICE) for k, v in b.items()}


@torch.no_grad()
def predict(model, dl):
    model.eval()
    return torch.cat([model(to_dev(b)).cpu() for b in dl]).numpy()


@torch.no_grad()
def eval_loss(model, dl):
    """Validation loss with the same rule as training: per-family mean over the whole validation set."""
    model.eval()
    num = 0
    den = 0
    for b in dl:
        b = to_dev(b)
        m = b["ym"] if "w" not in b else b["ym"] * b["w"]
        num = num + (((model(b) - b["y"]) ** 2) * m).sum(dim=0)
        den = den + m.sum(dim=0)
    seen = den > 0
    if not seen.any():
        raise ValueError("Validation set has no observed targets")
    return (num[seen] / den[seen]).mean().item()


# ---------- training loop ----------

def fit(model, train_dl, val_dl, cfg):
    """Train with early stopping and return comparable train/validation epoch losses."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, best_epoch, best_train_loss, bad = float("inf"), None, 0, float("nan"), 0
    history = []
    stop_reason = "epoch_limit"
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for b in train_dl:
            b = to_dev(b)
            opt.zero_grad()
            loss = balanced_masked_mse(model(b), b["y"], b["ym"], b.get("w"))
            if loss is None:                   # no targets in this batch
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        train_loss = eval_loss(model, train_dl)
        validation_loss = eval_loss(model, val_dl)
        if not np.isfinite([train_loss, validation_loss]).all():
            raise ValueError(f"Nonfinite training or validation loss at epoch {epoch}")
        improved = validation_loss < best - 1e-5
        if improved:
            best, best_epoch, best_train_loss, bad = validation_loss, epoch, train_loss, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        history.append(dict(epoch=epoch, train_loss=train_loss,
                            validation_loss=validation_loss, is_best=improved))
        if bad >= cfg["patience"]:
            stop_reason = "patience"
            break
    if best_state is None:
        raise ValueError("Training did not find a finite best validation checkpoint")
    model.load_state_dict(best_state)
    return dict(best_validation_loss=best, best_training_loss=best_train_loss,
                best_epoch=best_epoch, epochs_run=len(history),
                stop_reason=stop_reason, history=history)