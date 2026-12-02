# ## 1. Setup and configuration
# Section for our configuration (CFG) and other tuneable values
import random
from pathlib import Path
import numpy as np
import torch

SEED = 2026
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

SEP_COL = "separation_at_pass_forward" # We use a context-informed version of this value as our actual target

MIN_ROUTES = 20        # min routes WITH a separation value per family to get a target
MIN_ROUTE_REPS = 3     # min route-drill reps per WR

# Source of truth for each route's family
# FLAT and SCREEN are left out on purpose: they happen at or behind the line, so separation
# at pass forward means something different there.
ROUTE_FAMILY = {
    "GO": "vertical", "POST": "vertical", "CORNER": "vertical", "WHEEL": "vertical",
    "OUT": "break", "IN": "break", "CROSS": "break", "SLANT": "break", "ANGLE": "break",
    "HITCH": "short",
}
ROUTE_FAMS = sorted(set(ROUTE_FAMILY.values()))

# Splitting drill types into route and sprint. Excluded shuttle & 3 cone drills because of sparse data
FAMILY_OF_DRILL_TYPE = {"FORTY_YARD_DASH": "sprint", "SKILL_DRILLS_WR": "route"}
FAMILIES = sorted(set(FAMILY_OF_DRILL_TYPE.values()))
FAMILY_ID = {f: i for i, f in enumerate(FAMILIES)}

# Left out of model: ball-skill drills (not real routes)
EXCLUDE_BASE = {"GAUNTLET_DRILL", "OVER_SHOULDER_ADJUST"}

CFG = dict(
    T = 100,                              # fixed length every rep is resampled to
    channels = ["speed", "acc_tan", "acc_cent"],  # derived channels to overcome meaning deficiency in raw data (see kinematics) 
    min_routes_per_family = MIN_ROUTES,   # used by build_targets() in section 6
    min_reps_per_player = MIN_ROUTE_REPS, # used by make_player_table() in section 7
    hidden = 32,                  # LSTM hidden size
    drill_dim = 4,                # size of the drill embedding
    pool = "mean",                # "mean" | "max" | "weighted" | "attention"
    per_family_encoders = False,  # False = one shared LSTM; True = one LSTM per drill family
    use_attrs = True,             # feed official measurables into the head
    dropout = 0.3,
    lr = 1e-3, weight_decay = 1e-2,
    epochs = 200, patience = 20, batch_size = 16,
    n_folds = 5, n_seeds = 3,
)
if __name__ == "__main__":
    print(DEVICE, "| channels:", CFG["channels"])
