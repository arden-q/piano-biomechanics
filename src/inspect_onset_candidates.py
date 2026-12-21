
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "all_onset_candidates.csv"
OUTPUT_FILE = PROCESSED_DIR / "chopin_final_onsets.csv"
CORRECTIONS_FILE = PROCESSED_DIR / "manual_onset_corrections.csv"

EXPECTED_ATTACKS = 21

# Manual corrections: one borderline peak in each affected recording.
MANUAL_CORRECTIONS = [
    {"trial": "A08", "time_s": 4.629333, "onset_strength": 1.934102},
    {"trial": "B05", "time_s": 3.136000, "onset_strength": 1.896233},
    {"trial": "B07", "time_s": 3.781333, "onset_strength": 1.814987},
    {"trial": "B09", "time_s": 3.600000, "onset_strength": 1.799651},
]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find candidate file: {INPUT_FILE}"
        )

    candidates = pd.read_csv(INPUT_FILE)

    # Normalize common column-name variations.
    aliases = {
        "trial": ["trial", "Trial"],
        "time_s": ["time_s", "time", "onset_time_s"],
        "onset_strength": [
            "onset_strength",
            "strength",
            "onset_strength_value"
        ],
    }

    rename = {}

    for standard_name, possible_names in aliases.items():
        if standard_name not in candidates.columns:
            for possible_name in possible_names:
                if possible_name in candidates.columns:
                    rename[possible_name] = standard_name
                    break

    candidates = candidates.rename(columns=rename)

    required = {"trial", "time_s", "onset_strength"}
    missing = required - set(candidates.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}. "
            f"Available columns: {list(candidates.columns)}"
        )

    candidates["trial"] = candidates["trial"].astype(str)

    # Keep only the 20 Chopin trials.
    valid_trials = [
        f"{condition}{number:02d}"
        for condition in ["A", "B"]
        for number in range(1, 11)
    ]

    candidates = candidates[
        candidates["trial"].isin(valid_trials)
    ].copy()

    candidates["source"] = "automatic"

    corrections = pd.DataFrame(MANUAL_CORRECTIONS)
    corrections["source"] = "manual"

    # Save a separate record of the manual decisions.
    corrections.to_csv(CORRECTIONS_FILE, index=False)

    # Combine automatic detections and manual corrections.
    final = pd.concat(
        [candidates, corrections],
        ignore_index=True,
        sort=False
    )

    final["time_s"] = pd.to_numeric(final["time_s"])
    final["onset_strength"] = pd.to_numeric(
        final["onset_strength"]
    )

    final = final.sort_values(
        ["trial", "time_s"]
    ).reset_index(drop=True)

    # Assign attack numbers within each recording.
    final["attack_number"] = (
        final.groupby("trial").cumcount() + 1
    )

    counts = final.groupby("trial").size()

    print("\nFINAL ATTACK COUNTS")
    print("=" * 40)

    for trial in valid_trials:
        count = int(counts.get(trial, 0))
        status = "OK" if count == EXPECTED_ATTACKS else "CHECK"
        print(f"{trial}: {count} attacks [{status}]")

    incorrect = counts[counts != EXPECTED_ATTACKS]

    missing_trials = [
        trial for trial in valid_trials
        if trial not in counts.index
    ]

    if len(incorrect) > 0 or missing_trials:
        print("\nWARNING: Some recordings do not have 21 attacks.")
        print("Do not use this dataset for final rhythm analysis yet.")
    else:
        print("\nAll 20 recordings have exactly 21 attacks.")

    final.to_csv(OUTPUT_FILE, index=False)

    print(f"\nFinal dataset: {OUTPUT_FILE}")
    print(f"Manual corrections: {CORRECTIONS_FILE}")
    print(f"Total attacks: {len(final)}")


if __name__ == "__main__":
    main()
