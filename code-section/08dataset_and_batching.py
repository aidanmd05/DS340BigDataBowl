from torch.utils.data import Dataset
import numpy as np
import torch

# Dataset and batching
#
# Train/test/validation splits are decided per player: a set of reps (each `(T, C)`), their drill and family ids, an attribute vector, and the targets with their mask and weights.
#
# Players have different numbers of reps, so the collate function pads to the largest count in the batch and returns a boolean `mask` marking real reps. Every later module must respect that mask (padding must never influence pooling or attention).
# 
# AI ASSISTANCE: Masking idea was defined through conversation with agents after realizing the problem with different rep counts, 
# code implementation was done collaboratively
#
# Standardization of data uses statistics computed from the training fold only and is passed into the dataset.

def fit_scalers(train_player_ids, reps_by_player, attrs):
    """Channel and attribute mean/std from TRAIN players only."""
    allx = np.concatenate([r["x"] for player in train_player_ids for r in reps_by_player[player]], axis=0)  # (N*T, C)
    ch_mean, ch_std = allx.mean(0), allx.std(0) + 1e-6
    return ch_mean, ch_std, attrs.mean(0), attrs.std(0) + 1e-6

class PlayerDataset(Dataset):
    """Provide one player's standardized reps, attributes, and targets per item. One per player

    Variable rep counts are padded later by ``collate``.

    AI ASSISTANCE: Asked an agent how to build a DataLoader compatible dataset since lecture examples load them directly,
    worked collaboratively to implement it
    """

    def __init__(self, idx, player_ids, reps_by_player, attrs, Y, YM, W, scalers):
        self.idx, self.player_ids = idx, player_ids
        self.reps_by_player, self.attrs = reps_by_player, attrs
        self.Y, self.YM, self.W = Y, YM, W
        self.ch_mean, self.ch_std, self.a_mean, self.a_std = scalers
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        reps = self.reps_by_player[self.player_ids[j]]
        x = np.stack([(r["x"] - self.ch_mean) / self.ch_std for r in reps])      # (R, T, C)
        return dict(
            x=torch.tensor(x, dtype=torch.float32),
            drill=torch.tensor([r["drill_id"] for r in reps]),
            fam=torch.tensor([r["family_id"] for r in reps]),
            attrs=torch.tensor((self.attrs[j] - self.a_mean) / self.a_std, dtype=torch.float32),
            y=torch.tensor(self.Y[j]), ym=torch.tensor(self.YM[j]), w=torch.tensor(self.W[j]))

def collate(batch):
    """Pad the rep dimension to the max count in the batch and build the validity mask.
    AI ASSISTANCE: Implemented the code for the validity mask"""
    batch_size = len(batch)
    max_reps = max(example["x"].shape[0] for example in batch)
    num_timesteps, num_channels = batch[0]["x"].shape[1:]

    padded_x = torch.zeros(batch_size, max_reps, num_timesteps, num_channels)
    padded_drill_ids = torch.zeros(batch_size, max_reps, dtype=torch.long)
    padded_family_ids = torch.zeros(batch_size, max_reps, dtype=torch.long)
    rep_mask = torch.zeros(batch_size, max_reps, dtype=torch.bool)

    for player_index, example in enumerate(batch):
        num_reps = example["x"].shape[0]
        padded_x[player_index, :num_reps] = example["x"]
        padded_drill_ids[player_index, :num_reps] = example["drill"]
        padded_family_ids[player_index, :num_reps] = example["fam"]
        rep_mask[player_index, :num_reps] = True

    return {
        "x": padded_x,
        "drill": padded_drill_ids,
        "fam": padded_family_ids,
        "mask": rep_mask,
        "attrs": torch.stack([example["attrs"] for example in batch]),
        "y": torch.stack([example["y"] for example in batch]),
        "ym": torch.stack([example["ym"] for example in batch]),
        "w": torch.stack([example["w"] for example in batch]),
    }
