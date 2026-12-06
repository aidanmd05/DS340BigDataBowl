from importlib import import_module
import numpy as np
import torch
import torch.nn as nn

_section_01 = import_module('01setup')
DEVICE = _section_01.DEVICE

# - Targets: one separation score per route family (vertical, break, short), shape (players, 3).
# - Loss: balanced masked MSE. Each family counts equally, and only observed targets count.
# - Early stopping uses a validation set carved out of the TRAINING players, never the test fold.


# scaling on training players
def fit_target_scaler(y, mask, train):
    """Mean and std of each family's target, computed from training players that have that target.
    Needed because we can't precompute values, since its dependent on train splits to prevent data leakage"""
    mean = np.zeros(y.shape[1])
    std = np.ones(y.shape[1])
    for f in range(y.shape[1]):
        seen = train[mask[train, f]]          # training players with a target for family f
        mean[f] = y[seen, f].mean()
        std[f] = max(y[seen, f].std(), 1e-6)  # covers for div by 0 error
    return mean, std


def scale_targets(y, mask, mean, std):
    """Z-score the targets. Missing targets become 0 (the mask keeps them out of the loss)."""
    return np.where(mask, (y - mean) / std, 0).astype(np.float32)


def unscale_targets(z, mean, std):
    """Turn model predictions back into original separation units."""
    return z * std + mean


def balanced_masked_mse(pred, y, ym):
    """Mean squared error over observed targets, averaged per family so each family counts equally.
    ym: 1 where a target exists, 0 where it is missing.
    Returns None if the batch has no observed targets.

    AI ASSISTANCE: helped correctly apply mask to loss consideration, generated code for balancing loss between families on account of different amounts of data"""
    total = ym.sum(dim=0)
    seen = total > 0
    if not seen.any():
        return None
    per_family = (((pred - y) ** 2) * ym).sum(dim=0) / total.clamp(min=1e-8)
    return per_family[seen].mean()

def to_dev(b):
    return {k: v.to(DEVICE) for k, v in b.items()}

@torch.no_grad()
def predict(model, dl):
    model.eval()
    return torch.cat([model(to_dev(b)).cpu() for b in dl]).numpy()


@torch.no_grad()
def eval_loss(model, dataloader):
    """Validation loss with the same rule as training: per-family mean over the whole validation set."""
    model.eval()
    num = 0
    den = 0
    for batch in dataloader:
        batch = to_dev(batch)
        mask = batch["ym"]
        num = num + (((model(batch) - batch["y"]) ** 2) * mask).sum(dim=0)
        den = den + mask.sum(dim=0)

    families_with_targets = den > 0
    if not families_with_targets.any():
        raise ValueError("Data loader has no observed targets")
    return (num[families_with_targets] / den[families_with_targets]).mean().item()


# ---------- training loop ----------

def fit(model, train_dl, val_dl, cfg):
    """Train with early stopping and return comparable train/validation epoch losses."""
    penalty = cfg.get("attribute_penalty")
    parameters = model.parameters()
    if penalty:
        attribute_weight = model.attribute_head.weight
        parameters = [param for param in parameters if param is not attribute_weight]
        attribute_lr = cfg["attribute_lr"]
        decay = 2 * cfg["attribute_alpha"] if penalty == "l2" else 0.
        attribute_optimizer = torch.optim.SGD([attribute_weight], lr=attribute_lr,
                                              weight_decay=decay)
    opt = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, best_epoch, best_train_loss, bad = float("inf"), None, 0, float("nan"), 0
    history = [] # added history logging for inspection to see if more epochs were needed
    stop_reason = "epoch_limit"
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for batch in train_dl:
            batch = to_dev(batch)
            opt.zero_grad()
            if penalty:
                attribute_optimizer.zero_grad()
            loss = balanced_masked_mse(model(batch), batch["y"], batch["ym"])
            if loss is None:     # no targets in this batch
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0) # AI recommended for stablity
            opt.step()
            if penalty:
                attribute_optimizer.step()
                if penalty == "l1":
                    with torch.no_grad():
                        threshold = attribute_lr * cfg["attribute_alpha"]
                        attribute_weight.copy_(attribute_weight.sign() *
                                               (attribute_weight.abs() - threshold).clamp_min(0.))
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