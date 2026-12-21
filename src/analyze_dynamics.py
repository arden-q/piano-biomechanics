from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# 1. LOAD AND FILTER DATA

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

INTERVAL_FILE = DATA_DIR / "playing_intervals.csv"

TRIALS = [
    "A01", "B01", "B02", "A02", "A03",
    "B03", "B04", "A04", "A05", "B05",
    "B06", "A06", "A07", "B07", "B08",
    "A08", "A09", "B09", "B10", "A10"
]

MAX_GAP_MULTIPLIER = 3.0


# 2. CALCULATE MOVEMENT

def analyze_trial(trial, interval):

    file = DATA_DIR / f"chopin_{trial}_coordinates.csv"
    df = pd.read_csv(file)

    wrist = df[
        (df["handedness"] == "Right") &
        (df["landmark"] == "WRIST")
    ].copy()

    wrist = wrist[
        (wrist["frame"] >= interval["start_frame"]) &
        (wrist["frame"] <= interval["end_frame"]) &
        (wrist["timestamp_s"] >= interval["start_time_s"]) &
        (wrist["timestamp_s"] <= interval["end_time_s"])
    ].dropna(subset=["timestamp_s", "pixel_x", "pixel_y"])

    wrist = wrist.sort_values("timestamp_s")
    wrist = wrist.drop_duplicates(subset="frame")

    if len(wrist) < 3:
        raise ValueError(f"Too few wrist detections in {trial}")

    x = wrist["pixel_x"].to_numpy()
    y = wrist["pixel_y"].to_numpy()
    t = wrist["timestamp_s"].to_numpy()

    dx = np.diff(x)
    dy = np.diff(y)
    dt = np.diff(t)

    distances = np.sqrt(dx**2 + dy**2)

    valid = (dt > 0) & np.isfinite(dt)

    normal_dt = np.median(dt[valid])
    valid &= dt <= normal_dt * MAX_GAP_MULTIPLIER

    speeds = distances[valid] / dt[valid]

    mean_speed = np.mean(speeds)
    path_length = np.sum(distances[valid])

    expected_frames = (
        int(interval["end_frame"]) -
        int(interval["start_frame"]) + 1
    )

    tracking_coverage = wrist["frame"].nunique() / expected_frames

    return {
        "trial": trial,
        "condition": interval["condition"],
        "mean_speed_px_s": mean_speed,
        "path_length_px": path_length,
        "tracking_coverage": tracking_coverage
    }


def run_paired_stats(summary_df, column, label, unit):
    df_copy = summary_df.copy()
    df_copy["pair"] = df_copy["trial"].str[1:]

    paired = df_copy.pivot(
        index="pair",
        columns="condition",
        values=column
    )

    if paired[["A", "B"]].isna().any().any():
        raise ValueError(f"Some A/B trial pairs are missing for {column}.")

    diff = (paired["A"] - paired["B"]).to_numpy()
    n = len(diff)
    df = n - 1

    mean_diff = np.mean(diff)
    sd_diff = np.std(diff, ddof=1)
    se_diff = sd_diff / np.sqrt(n)

    t_stat, p_value = stats.ttest_rel(paired["A"], paired["B"])
    t_crit = stats.t.ppf(0.975, df)

    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff

    cohens_dz = mean_diff / sd_diff

    print(f"\nPAIRED STATS — {label} (n = 10 pairs, df = 9)")
    print("-" * 55)
    print(f"Mean paired difference (A - B): {mean_diff:+.3f} {unit}")
    print(f"95% CI:                         [{ci_low:+.3f}, {ci_high:+.3f}] {unit}")
    print(f"Paired t-test:                  t({df}) = {t_stat:.3f}, p = {p_value:.3e}")
    print(f"Effect size (Cohen's d_z):      {cohens_dz:.3f}")


# 3. RUN AND SAVE

def main():

    intervals = pd.read_csv(INTERVAL_FILE).set_index("trial")

    results = []

    for trial in TRIALS:
        if trial not in intervals.index:
            raise ValueError(f"Missing playing interval for {trial}")

        interval = intervals.loc[trial]
        results.append(analyze_trial(trial, interval))

        print(f"Processed {trial}")

    summary = pd.DataFrame(results)

    if len(summary) != 20:
        raise ValueError("Expected exactly 20 trials.")

    output = DATA_DIR / "chopin_kinematics_summary.csv"
    summary.to_csv(output, index=False)

    print("\nKINEMATICS RESULTS")
    print(summary.groupby("condition")[
        ["mean_speed_px_s", "path_length_px", "tracking_coverage"]
    ].mean().round(3))

    run_paired_stats(summary, "mean_speed_px_s", "MEAN WRIST SPEED", "px/s")
    run_paired_stats(summary, "path_length_px", "WRIST PATH LENGTH", "px")

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()