from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"

KINEMATICS_FILE = PROCESSED_DIR / "chopin_kinematics_summary.csv"
DYNAMICS_FILE = PROCESSED_DIR / "chopin_dynamic_events.csv"


def plot_wrist_speed_paired(kinematics_df, output_path):
    df = kinematics_df.copy()
    df["pair"] = df["trial"].str[1:]

    paired = df.pivot(
        index="pair",
        columns="condition",
        values="mean_speed_px_s"
    ).sort_index()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    x_positions = [0, 1]
    for pair_id, row in paired.iterrows():
        ax.plot(
            x_positions,
            [row["A"], row["B"]],
            color="#4c72b0",
            alpha=0.65,
            linewidth=1.5,
            marker="o",
            markersize=6
        )

    # Highlight condition means
    mean_a = paired["A"].mean()
    mean_b = paired["B"].mean()
    ax.plot(
        x_positions,
        [mean_a, mean_b],
        color="#1a1a1a",
        linewidth=2.8,
        marker="D",
        markersize=8,
        label="Condition mean"
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        ["Condition A\n(Natural Wrist)", "Condition B\n(Stiffened Wrist)"],
        fontsize=10
    )
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("Mean Wrist Speed (px/s)", fontsize=10)
    ax.set_title("Paired Mean Wrist Speed (n = 10 pairs)", fontsize=11, pad=12)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_rms_differences(events_df, output_path):
    trial_means = (
        events_df.groupby(["trial", "condition"])["rms_db"]
        .mean()
        .reset_index(name="mean_rms_db")
    )
    trial_means["pair"] = trial_means["trial"].str[1:]

    paired = trial_means.pivot(
        index="pair",
        columns="condition",
        values="mean_rms_db"
    ).sort_index()

    diff = paired["A"] - paired["B"]
    n = len(diff)
    mean_diff = diff.mean()
    se_diff = diff.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, n - 1)
    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff

    fig, ax = plt.subplots(figsize=(7, 4.2))

    x_idx = np.arange(n)
    colors = ["#2b8a3e" if val >= 0 else "#c92a2a" for val in diff]

    ax.axhline(0, color="#666666", linestyle="--", linewidth=1.2, label="Zero difference")
    ax.axhspan(ci_low, ci_high, color="#4c72b0", alpha=0.15, label="95% CI")
    ax.axhline(mean_diff, color="#1a1a1a", linewidth=2, label=f"Mean ({mean_diff:+.3f} dB)")

    ax.scatter(x_idx, diff, color=colors, s=70, zorder=3)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(paired.index, fontsize=9)
    ax.set_xlabel("Matched Trial Pair (A − B)", fontsize=10)
    ax.set_ylabel("RMS Difference, A − B (dB)", fontsize=10)
    ax.set_title("Paired RMS Amplitude Differences (n = 10 pairs)", fontsize=11, pad=12)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    kinematics = pd.read_csv(KINEMATICS_FILE)
    events = pd.read_csv(DYNAMICS_FILE)

    plot_wrist_speed_paired(
        kinematics,
        OUTPUT_DIR / "figure1_wrist_speed_paired.png"
    )
    plot_rms_differences(
        events,
        OUTPUT_DIR / "figure2_rms_differences.png"
    )


if __name__ == "__main__":
    main()