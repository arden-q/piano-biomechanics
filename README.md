# The Relationship Between Wrist Movement Strategy and Acoustic Output During Rapid Piano Octave Passages

This independent research project investigates how intentionally stiffening the wrist (Condition B), compared with natural wrist movement (Condition A), affects observable 2D wrist kinematics and recorded digital RMS amplitude during the rapid octave section of Chopin's *Scherzo No. 3*.

> **Scope Note:** This study measures observable 2D wrist movement (in pixels) and recorded digital signal amplitude (dBFS). It does not directly measure physiological muscle tension, joint torque, injury risk, calibrated sound pressure level (SPL), or perceived musical quality.

## Key Results (n = 10 Matched Pairs, df = 9)

| Measurement | Condition A (Natural) | Condition B (Stiffened) | Mean Diff (A − B) | 95% CI | Paired t-test | Cohen's d_z |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mean wrist speed | 886.622 px/s | 668.656 px/s | +217.966 px/s | [+191.497, +244.435] px/s | t(9) = 18.628, p = 1.70 × 10⁻⁸ | 5.891 |
| Wrist path length | 4132.916 px | 3051.699 px | +1081.217 px | [+946.538, +1215.897] px | t(9) = 18.161, p = 2.12 × 10⁻⁸ | 5.743 |
| Mean RMS amplitude | −28.459 dBFS | −28.894 dBFS | +0.435 dB | [+0.100, +0.770] dB | t(9) = 2.934, p = 0.0167 | 0.928 |

Tracking coverage was approximately 99.6% in both conditions. All 21 octave attacks within each recording were averaged into a single trial mean before pairing to avoid pseudoreplication.

## Repository Structure
- `src/` — Active Python scripts for kinematic analysis (`analyze_kinematics.py`), RMS and statistical analysis (`analyze_dynamics.py`), figure generation (`make_figures.py`), and onset inspection.
- `data/processed/` — Wrist tracking coordinate CSVs, manually marked playing intervals, verified onset timestamps (`chopin_final_onsets.csv`), onset verification logs, and summary datasets.
- `outputs/` — Final summary figures (`figure1_wrist_speed_paired.png`, `figure2_rms_differences.png`).
- `outputs/graphs/` — Onset diagnostic plots documenting the four manually verified borderline attacks (`A08`, `B05`, `B07`, `B09`).


## AI Disclosure
I designed the experiment, collected the raw data, chose the primary kinematic and acoustic metrics, performed the manual onset verification, and wrote the final interpretations. I used Google Gemini to help write and debug the Python scripts for data processing, statistical analysis, and figure generation, as well as to assist with the statistical formulas and the editing and formatting of this paper.
```[cite: 1, 2]
