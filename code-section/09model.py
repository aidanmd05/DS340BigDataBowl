from importlib import import_module
import torch.nn as nn
import torch

_section_01 = import_module('01setup')
FAMILIES = _section_01.FAMILIES

# Model code
#
# Three parts, each a variation point:
#
# 1. RepEncoder: an LSTM over one rep. The drill embedding is concatenated to every timestep, so a shared LSTM can still behave differently per drill. With `per_family_encoders=True` each drill family gets its own LSTM (bias-variance tradeoff: more specialization, less data per model).
# 2. Pooling over the reps of a player, respecting the mask: 
#       `mean`
#       `max`
#       `weighted` (one learned score per rep, softmax)
#       `attention` (a single small self-attention block, then mean over valid reps).
#
# 3. Head: an MLP that outputs one value per route family (multi-output), can add optional attributes (combine measurables) concatenated to the player vector.

class RepEncoder(nn.Module):
    """
    LSTM over one rep; drill embedding added at every timestep.
    AI/WEB ASSISTANCE: Structure pulled from https://www.geeksforgeeks.org/deep-learning/long-short-term-memory-networks-using-pytorch/
    AI used to fill in gaps in knowledge when bugs occurred after initial try.
    """
    def __init__(self, n_channels, n_drills, drill_dim, hidden, dropout):
        super().__init__()
        self.drill_emb = nn.Embedding(n_drills, drill_dim) 
        self.lstm = nn.LSTM(n_channels + drill_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
    def forward(self, x, drill_id):  # one sequence and drill id per rep
        d = self.drill_emb(drill_id).unsqueeze(1).expand(-1, x.size(1), -1)
        _, (h, _) = self.lstm(torch.cat([x, d], dim=-1))
        return self.drop(h[-1])  # one encoded vector per rep

class Pool(nn.Module):
    """Combine each player's rep vectors into one vector, ignores padded positions determined by mask.
    Changes what method based on input: mean, max, weighted, self-attention
    
    AI ASSISTANCE: helped implement weighted and self-attention methods, helped implement mask interpretation code for zeroing out collated values"""
    def __init__(self, kind, dim, heads=2, dropout=0.1):
        super().__init__()
        self.kind = kind
        self.last_weights = None
        if kind == "weighted":
            self.score = nn.Linear(dim, 1)
        if kind == "attention":
            self.mha = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(dim)
    def forward(self, rep_vectors, mask):
        mask_for_features = mask.unsqueeze(-1).float()
        if self.kind == "mean":
            return (rep_vectors * mask_for_features).sum(1) / mask_for_features.sum(1).clamp(min=1)
        if self.kind == "max":
            return rep_vectors.masked_fill(~mask.unsqueeze(-1), -1e9).max(1).values
        if self.kind == "weighted":
            rep_scores = self.score(rep_vectors).squeeze(-1).masked_fill(~mask, -1e9)
            rep_weights = torch.softmax(rep_scores, dim=1)
            self.last_weights = rep_weights.detach()
            return (rep_weights.unsqueeze(-1) * rep_vectors).sum(1)
        if self.kind == "attention":
            attention_output, attention_weights = self.mha(
                rep_vectors, rep_vectors, rep_vectors,
                key_padding_mask=~mask, need_weights=True)
            self.last_weights = attention_weights.detach()
            updated_rep_vectors = self.norm(rep_vectors + attention_output)
            return (updated_rep_vectors * mask_for_features).sum(1) / mask_for_features.sum(1).clamp(min=1)
        raise ValueError(self.kind)

class PlayerModel(nn.Module):
    """Full model structure for rep encoding, pooling, and the dense final layer
    
    AI ASSISTANCE: Helped build from a single rep encoder to a variable state where we can set up 1 encoder per route family instead"""
    def __init__(self, n_channels, n_drills, n_attrs, n_out, cfg):
        super().__init__()
        self.cfg = cfg
        n_enc = len(FAMILIES) if cfg["per_family_encoders"] else 1
        self.encoders = nn.ModuleDict({str(i): RepEncoder(n_channels, n_drills, cfg["drill_dim"],
                                                          cfg["hidden"], cfg["dropout"])
                                       for i in range(n_enc)})
        self.pool = Pool(cfg["pool"], cfg["hidden"])
        self.attribute_head = None
        if cfg.get("attribute_penalty") or cfg.get("separate_attribute_head"):
            self.attribute_head = nn.Linear(n_attrs, n_out, bias=False)
            nn.init.zeros_(self.attribute_head.weight)
        concatenate_attrs = cfg["use_attrs"] and self.attribute_head is None
        head_in = cfg["hidden"] + (n_attrs if concatenate_attrs else 0)
        if cfg.get("attributes_only"):
            head_in = n_attrs
        self.head = nn.Sequential(nn.Linear(head_in, 32), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                  nn.Linear(32, n_out))
    def encode_reps(self, x, drill, fam, mask):
        batch_size, reps_per_player, num_timesteps, num_channels = x.shape
        flattened_sequences = x.reshape(
            batch_size * reps_per_player, num_timesteps, num_channels) # flatten into one row per sequence
        flattened_drill_ids = drill.reshape(-1)
        flattened_family_ids = (
            fam.reshape(-1) if self.cfg["per_family_encoders"]
            else torch.zeros_like(flattened_drill_ids))
        valid_reps = mask.reshape(-1)
        encoded_reps = x.new_zeros(
            batch_size * reps_per_player, self.cfg["hidden"])

        for encoder_id, encoder in self.encoders.items():
            reps_for_encoder = (
                flattened_family_ids == int(encoder_id)) & valid_reps
            if reps_for_encoder.any():
                encoded_reps[reps_for_encoder] = encoder(
                    flattened_sequences[reps_for_encoder],
                    flattened_drill_ids[reps_for_encoder])

        return encoded_reps.reshape(batch_size, reps_per_player, -1)
    def forward(self, batch):
        if self.cfg.get("attributes_only"):
            return self.head(batch["attrs"])
        rep_vectors = self.encode_reps(batch["x"], batch["drill"], batch["fam"], batch["mask"])
        player_vector = self.pool(rep_vectors, batch["mask"])
        if self.attribute_head is not None:
            return self.head(player_vector) + self.attribute_head(batch["attrs"])
        if self.cfg["use_attrs"]:
            player_vector = torch.cat([player_vector, batch["attrs"]], dim=-1)
        return self.head(player_vector)
