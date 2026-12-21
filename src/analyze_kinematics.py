
from pathlib import Path

import numpy as np
import pandas as pd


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

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
