from importlib import import_module
from pipeline_display import display
import numpy as np
import pandas as pd

# imported values/data
_section_01 = import_module('01setup')
EXCLUDE_BASE = _section_01.EXCLUDE_BASE
FAMILY_OF_DRILL_TYPE = _section_01.FAMILY_OF_DRILL_TYPE
MIN_ROUTES = _section_01.MIN_ROUTES
MIN_ROUTE_REPS = _section_01.MIN_ROUTE_REPS
ROUTE_FAMILY = _section_01.ROUTE_FAMILY
ROUTE_FAMS = _section_01.ROUTE_FAMS
SEP_COL = _section_01.SEP_COL
_section_02 = import_module('02load_data')
wr_ids = _section_02.wr_ids
wr_only_play = _section_02.wr_only_play
wr_only_players = _section_02.wr_only_players
wr_only_results = _section_02.wr_only_results
wr_only_trk = _section_02.wr_only_trk

# 3. Data audit (not part of "production" model pipeline, but shows how we made decisions)

# Get one row per Combine drill attempt
KEYS = ["event_id", "nfl_id"]          # identifies one drill attempt

# Fixes some data inconsistencies in the drill information between years
def parse_drill(name):
    """Return the canonical drill base and side for a raw drill name."""
    if name == "CIRCUS_ROUTE_LEFT":
        return "POST_CORNER", "LEFT"
    n = name.replace("_ROUTE", "")             # merges SPEED_OUT_ROUTE_LEFT / SPEED_OUT_LEFT
    side = "LEFT" if n.endswith("_LEFT") else "RIGHT" if n.endswith("_RIGHT") else None
    base = n.rsplit("_", 1)[0] if side else n
    return base, side

trk_player = wr_only_trk[wr_only_trk["entity_type"] == "PLAYER"].copy()

attempt_groups = trk_player.groupby(KEYS)
attempt_summary = attempt_groups.agg(
    drill_type=("drill_type", "first"),
    drill_name=("drill_name", "first"),
    draft_year=("draft_year", "first"),
    attempt=("attempt", "first"),
    n_frames=("time", "count"),
)
wr_attempts = attempt_summary.reset_index()

parsed_drills = {}
for drill_name in wr_attempts["drill_name"].unique():
    parsed_drills[drill_name] = parse_drill(drill_name)

base_names = []
sides = []
for drill_name in wr_attempts["drill_name"]:
    base_name, side = parsed_drills[drill_name]
    base_names.append(base_name)
    sides.append(side)

wr_attempts["base"] = base_names
wr_attempts["side"] = sides

has_supported_drill_type = wr_attempts["drill_type"].isin(FAMILY_OF_DRILL_TYPE)
is_not_excluded_drill = ~wr_attempts["base"].isin(EXCLUDE_BASE)
wr_attempts["in_scope"] = has_supported_drill_type & is_not_excluded_drill

# Players and reps per base drill across draft years (id any data gaps between years)
if __name__ == "__main__":
    print("WRs per drill")
    display(wr_attempts.pivot_table(index=["drill_type", "base"], columns="draft_year",
                                    values="nfl_id", aggfunc="nunique", fill_value=0))
    print("Reps per drill")
    display(wr_attempts.pivot_table(index=["drill_type", "base"], columns="draft_year",
                                    values="event_id", aggfunc="nunique", fill_value=0))


# Route Reps per WR
route_reps_per_wr = (wr_attempts[(wr_attempts["drill_type"] == "SKILL_DRILLS_WR") & wr_attempts["in_scope"]]
                     .groupby("nfl_id").size()
                     .reindex(sorted(wr_ids), fill_value=0))     # WRs with no route reps show as 0
if __name__ == "__main__":
    print("route-drill reps per WR:")
    print(route_reps_per_wr.describe().round(1).to_string())
    print("WRs with fewer than MIN_ROUTE_REPS route reps:", int((route_reps_per_wr < MIN_ROUTE_REPS).sum()))
    print("WRs with fewer than 6 route reps:           ", int((route_reps_per_wr < 6).sum()))


# Separation targets per WR per route family
routes = wr_only_play[wr_only_play["route_ran"].notna()].copy()
routes["has_sep"] = routes[SEP_COL].notna()
routes["fam"] = routes["route_ran"].map(ROUTE_FAMILY)

if __name__ == "__main__":
    print("WR route rows:", len(routes), "| non-null separation rate:", round(routes["has_sep"].mean(), 3))
    print("route_ran values left out of every family:", sorted(routes.loc[routes["fam"].isna(), "route_ran"].unique())) # Should print flat & screen

# Separation by route family, specifically the number of WRs with enough non-null values per route family
have = routes[routes["has_sep"] & routes["fam"].notna()].copy()
have["sep_adj"] = have[SEP_COL] - have.groupby("route_ran")[SEP_COL].transform("mean")

route_counts_per_player_family = (have.groupby(["nfl_id", "fam"]).size().unstack(fill_value=0)
       .reindex(index=sorted(wr_ids), columns=ROUTE_FAMS, fill_value=0))

if __name__ == "__main__":
    print("\nWRs with at least N separation values, by family:")
    print(pd.DataFrame({f"N>={t}": (route_counts_per_player_family >= t).sum() for t in [10, 15, 20, 25]}).to_string())
    print("\nWRs by number of families meeting MIN_ROUTES:")
    print((route_counts_per_player_family >= MIN_ROUTES).sum(axis=1).value_counts().sort_index().to_string())
    # Selected a min value of 20 based on these values (balance of reducing noise and having enough data), see below


# Print number of WRs based on tunable MIN_ROUTE number
qualified = (route_counts_per_player_family >= MIN_ROUTES).sum()
if __name__ == "__main__":
    print(f"Require at least {MIN_ROUTES} routes with separation per family.")
    print("WRs meeting the rule by family:")
    print(qualified.to_string())


# WRs with usable Combine reps AND usable targets
def usable_table(wr_combine_attempts, per):
    """Uses combine attempts and route_counts_per_player_family (per) to give the WRs with both useable 
    combine reps and usable in-game targets in the NFL
    AI ASSISTANCE: condensed previous code by combining multiple dataframe operations into single lines, edited print statements for reading ease""" 

    min_routes = MIN_ROUTES
    min_reps = MIN_ROUTE_REPS
    route_reps = (wr_combine_attempts[(wr_combine_attempts["drill_type"] == "SKILL_DRILLS_WR") & ~wr_combine_attempts["base"].isin(EXCLUDE_BASE)]
                  .groupby("nfl_id").size().rename("combine_route_reps"))
    forty_reps = wr_combine_attempts[wr_combine_attempts["drill_type"] == "FORTY_YARD_DASH"].groupby("nfl_id").size().rename("forty_reps")
    fams = list(per.columns)
    all_players = (pd.DataFrame(index=sorted(wr_ids))
           .join(wr_only_players.set_index("nfl_id")[["display_name"]])
           .join(wr_only_results.set_index("nfl_id")[["draft_year"]])
           .join(route_reps).join(forty_reps).join(per))
    fill_cols = ["combine_route_reps", "forty_reps"] + fams
    all_players[fill_cols] = all_players[fill_cols].fillna(0)
    all_players["has_reps"] = all_players["combine_route_reps"] >= min_reps
    all_players["n_fams"] = (all_players[fams] >= min_routes).sum(axis=1)
    usable = all_players[all_players["has_reps"] & (all_players["n_fams"] >= 1)]
    if __name__ == "__main__":
        print(f"MIN_ROUTES={min_routes}, MIN_ROUTE_REPS={min_reps}")
        print("WRs considered:           ", len(all_players))
        print("with enough route reps:   ", int(all_players["has_reps"].sum()))
        print("with >= 1 family target:  ", int((all_players["n_fams"] >= 1).sum()))
        print("usable (both):            ", len(usable))
        print("usable per family:        ", {f: int(((all_players[f] >= min_routes) & all_players["has_reps"]).sum()) for f in fams})
        print("usable by draft class:    ", usable["draft_year"].value_counts().sort_index().to_dict())
    return all_players, usable

all_players, usable = usable_table(wr_attempts, route_counts_per_player_family)
if __name__ == "__main__":
    print("\nDropped WRs and why:")
    display(all_players[~all_players.index.isin(usable.index)][["display_name", "draft_year", "combine_route_reps", "forty_reps"] + ROUTE_FAMS])



# Data coverage for official combine measurements
official_cols = ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_span",
                 "ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle", "bench_reps"]
official_cols = [c for c in official_cols if c in wr_only_results.columns]
if __name__ == "__main__":
    print(f"Non-null counts over {len(wr_only_results)} WR rows:")
    print(wr_only_results[official_cols].notna().sum().to_string())
# Leaves out NGS (Next Generation Stats) values since these values undergo a ML process themselves
# and may be correlated with combine values already fed in (avoid data leakage)
