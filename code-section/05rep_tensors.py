from importlib import import_module
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

_section_01 = import_module('01setup')
CFG = _section_01.CFG
FAMILY_ID = _section_01.FAMILY_ID
FAMILY_OF_DRILL_TYPE = _section_01.FAMILY_OF_DRILL_TYPE
SEED = _section_01.SEED
_section_03 = import_module('03data_audit')
KEYS = _section_03.KEYS
_section_04 = import_module('04cleaning_and_kinematics')
wr_trk = _section_04.wr_trk

# Turning reps into dimension-consistent tensors
#
# Each rep becomes an array of shape `(T, C)`:
# 1. Trim out any delay to movement starting w/ a speed threshold
# 2. Trim end depending on data:
#      - Sprint: stop after speed drops below half-peak-speed. Trims out any jogging after the sprint finishes
#      - Routes: don't trim, no good way to define slowing on purpose vs after finish (ball data was inconsistent)
# 3. Interpolate selected channels against actual timestamps to fixed length T.
# 4. Append actual elapsed duration as an extra constant channel.
# 5. Standardize with training-fold statistics in the evaluation/dataset code.
#
# Output: a list of rep dicts that every later section consumes.

def resample(arr, T):
    """Linearly resample a (n, C) array to (T, C).
    AI ASSISTANCE: Worked collaboratively with agent to ensure resampling was done correctly for model performance"""
    n = len(arr)
    if n == 1:
        return np.repeat(arr, T, axis=0)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, T)
    return np.stack([np.interp(dst, src, arr[:, c]) for c in range(arr.shape[1])], axis=1)

def find_segment(rep_df, family):
    """Trim movement based on rules commented above"""
    speed = rep_df["speed"].to_numpy()
    moving = np.flatnonzero(speed > 0.5)
    if len(moving) < 5:
        return None
    first_frame, last_frame = int(moving[0]), int(moving[-1]) + 1
    if family == "sprint":
        peak = first_frame + int(np.argmax(speed[first_frame:last_frame]))
        rollout = np.flatnonzero(speed[peak:last_frame] < 0.5 * speed[peak])
        if len(rollout):
            last_frame = peak + int(rollout[0])
    return (first_frame, last_frame) if last_frame - first_frame >= 5 else None

# Build stable integer id for every canonical drill name (used for the drill embedding)
DRILL_IDS = {d: i for i, d in enumerate(sorted(wr_trk["drill_name"].unique()))}

def build_reps(df, T=None, channels=None):
    """One dict per usable rep: x (T, C+1), drill_id, family_id, nfl_id, draft_year."""
    T = CFG["T"] if T is None else T
    channels = CFG["channels"] if channels is None else channels
    reps = []
    for (event_id, nfl_id), rep in df.groupby(KEYS):
        rep = rep.sort_values("time")
        
        dt_type = rep["drill_type"].iloc[0]
        family = FAMILY_OF_DRILL_TYPE.get(dt_type)
        if family is None:
            continue    # drill types we are not using
        seg = find_segment(rep, family)
        if seg is None:
            continue
        first_frame, last_frame = seg
        arr = rep[channels].to_numpy()[first_frame:last_frame]
        segment_times = rep["time"].iloc[first_frame:last_frame]
        segment_start_time = rep["time"].iloc[first_frame]
        elapsed_times = segment_times - segment_start_time
        times = elapsed_times.dt.total_seconds().to_numpy()
        duration = float(times[-1])
        
        if duration <= 0 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid segment in attempt {event_id}, player {nfl_id}")
        # AI ASSISTANCE: rewrote code to build the x values correctly
        x = np.stack([np.interp(np.linspace(0, duration, T), times, arr[:, c])
                      for c in range(arr.shape[1])], axis=1)
        x = np.concatenate([x, np.full((T, 1), duration)], axis=1)   # constant duration channel
        reps.append(dict(x=x.astype(np.float32), event_id=event_id, nfl_id=nfl_id, draft_year=rep["draft_year"].iloc[0],
                         drill_id=DRILL_IDS[rep["drill_name"].iloc[0]], family_id=FAMILY_ID[family]))
    return reps

reps = build_reps(wr_trk)
if __name__ == "__main__":
    print(len(reps), "reps for", len({r["nfl_id"] for r in reps}), "WRs")

# AI ASSISTANCE: Built plotting code to sanity check the resampling retains movement information
def plot_reps_per_family(rep_list, channels=None, n_per_family=6, seed=SEED):
    """Plot sampled speed traces by family; return the figure for saving or display.

    Progress is normalized within each trimmed rep, not elapsed seconds.
    These traces are resampled but have not been standardized for training.
    """
    if n_per_family < 1:
        raise ValueError("n_per_family must be at least 1")
    channels = CFG["channels"] if channels is None else channels
    speed_channel = "speed" if "speed" in channels else "s"
    if speed_channel not in channels:
        raise ValueError("The channel set must include speed or s to plot speed.")
    speed_idx = channels.index(speed_channel)
    families = [(name, fid) for name, fid in sorted(FAMILY_ID.items())
                if any(r["family_id"] == fid for r in rep_list)]
    if not families:
        raise ValueError("No reps available to plot.")

    rng = np.random.default_rng(seed)
    drill_names = {value: name for name, value in DRILL_IDS.items()}
    fig, axes = plt.subplots(len(families), 1, figsize=(11, 4 * len(families)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (family, fid) in zip(axes[:, 0], families):
        candidates = [r for r in rep_list if r["family_id"] == fid]
        chosen = rng.choice(len(candidates), size=min(n_per_family, len(candidates)),
                            replace=False)
        for idx in chosen:
            rep = candidates[idx]
            progress = np.linspace(0, 100, len(rep["x"]))
            drill = drill_names.get(rep["drill_id"], str(rep["drill_id"]))
            duration = rep["x"][0, -1]
            ax.plot(progress, rep["x"][:, speed_idx], alpha=0.8,
                    label=f'{rep["nfl_id"]} | {drill} | {duration:.1f}s')
        ax.set_title(f"{family.title()}: {len(chosen)} examples / {len(candidates)} total reps")
        ax.set_ylabel("Speed (yd/s)")
        ax.grid(alpha=0.25)
        ax.legend(title="Player ID | Drill | Duration", fontsize=8)
    axes[-1, 0].set_xlabel("Progress through trimmed rep (%)")
    fig.suptitle("Resampled Combine reps by drill family")
    fig.tight_layout()
    return fig


def plot_rep_sanity(rep_list, n_per_family=6):
    """Compatibility entry point returning the figure and a (families, 1) axes array."""
    fig = plot_reps_per_family(rep_list, n_per_family=n_per_family)
    return fig, np.asarray(fig.axes, dtype=object).reshape(-1, 1)


if __name__ == "__main__":
    fig = plot_reps_per_family(reps)
    output = Path(__file__).resolve().parents[1] / "outputs" / "rep_traces_by_family.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print("Saved", output)
    plt.show()
