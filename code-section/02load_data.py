from importlib import import_module
import pandas as pd

_section_01 = import_module('01setup')
DATA_DIR = _section_01.DATA_DIR
SEP_COL = _section_01.SEP_COL

# 2. Load the WR-only files
#
# WR-only tables were pre-computed and saved for effiency (grabbed id values for all WRs, stripped relevant datasets to only those rows)
# WRs are defined by `nfl_position == "WR"` in `players.csv` 
# 
# We provide code to build them if needed, but they are not built if the csv files are already under /data/
# Combine tracking has `entity_type` `PLAYER` and `BALL` rows. Ball rows carry the player's `nfl_id` (they survive the WR filter) and are filtered out manually.
# Ball tracking wasn't consistent enough for use across players
# `time` is parsed to a datetime

WR_FILES = {k: DATA_DIR / f"wr_only_{k}.csv" for k in ["players", "results", "trk", "play"]}

def build_wr_files():
    """Requires raw full datasets from the Big Data Bowl 2026 site to build condensed dataset. 
    Skipped when the WR-only files already exist."""

    players_full = pd.read_csv(DATA_DIR / "players.csv")
    ids = set(players_full.loc[players_full["nfl_position"] == "WR", "nfl_id"])
    sources = {"players": "players.csv", "results": "combine_results.csv",
               "trk": "combine_tracking.csv", "play": "player_play.csv"}
    for key, fname in sources.items():
        df = pd.read_csv(DATA_DIR / fname)
        df[df["nfl_id"].isin(ids)].to_csv(WR_FILES[key], index=False)
        if __name__ == "__main__":
            print("wrote", WR_FILES[key])

if not all(p.exists() for p in WR_FILES.values()):
    build_wr_files()

wr_only_players = pd.read_csv(WR_FILES["players"])
wr_only_results = pd.read_csv(WR_FILES["results"])
wr_only_trk     = pd.read_csv(WR_FILES["trk"], parse_dates=["time"])
wr_only_play    = pd.read_csv(WR_FILES["play"], low_memory=False)

# Dataframes abbreviated going forward
players, results, play = wr_only_players, wr_only_results, wr_only_play
wr_ids = set(wr_only_players["nfl_id"])

# Sanity checks if walking through files sequentially (code runs through files automatically)
if __name__ == "__main__":
    for name, df in [("players", wr_only_players), ("results", wr_only_results),
                     ("trk", wr_only_trk), ("play", wr_only_play)]:
        print(f"{name:8s} {df.shape}")

    print("\nWRs in players:", len(wr_ids))
    print("WRs in results:", wr_only_results["nfl_id"].nunique())
    print("WRs with Combine tracking:", wr_only_trk["nfl_id"].nunique())
    print("WRs with no tracking:", sorted(wr_ids - set(wr_only_trk["nfl_id"].dropna())))

    print("\nentity_type:", wr_only_trk["entity_type"].value_counts(dropna=False).to_dict())
    print("null nfl_id in tracking:", int(wr_only_trk["nfl_id"].isna().sum()))
    print("time dtype:", wr_only_trk["time"].dtype)

need = {"play": [SEP_COL, "route_ran", "nfl_id"],
        "trk": ["event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt",
                "draft_year", "x", "y", "s", "a", "dir"],
        "results": ["nfl_id", "draft_year", "combine_position"]}
for key, cols in need.items():
    df = {"play": wr_only_play, "trk": wr_only_trk, "results": wr_only_results}[key]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {key}: {missing}")


# We restricted to only regular season games to moderate the influence of team success -> more games -> more data
REGULAR_SEASON_ONLY = True
GAMES_PATH = DATA_DIR / "games.csv"
if REGULAR_SEASON_ONLY:
    alternate_games_path = DATA_DIR.parent / "nfl-big-data-bowl-2027" / "games.csv"
    if not GAMES_PATH.exists() and alternate_games_path.exists():
        GAMES_PATH = alternate_games_path
    games = pd.read_csv(GAMES_PATH)
    unknown = set(wr_only_play["game_id"]) - set(games["game_id"])
    if unknown:
        raise ValueError(f"Play rows reference {len(unknown)} unknown game IDs")
    reg_games = set(games.loc[games["season_type"] == "REG", "game_id"])
    wr_only_play = wr_only_play[wr_only_play["game_id"].isin(reg_games)].copy()
    play = wr_only_play
    if __name__ == "__main__":
        print("play rows after regular-season filter:", len(play))
