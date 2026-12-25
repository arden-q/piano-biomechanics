# Piano Biomechanics and Acoustic Analysis

This project looks at how stiffening the wrist (Condition B) vs. playing with a natural wrist (Condition A) affects 2D wrist movement and recorded digital RMS amplitude during the rapid octave passage of Chopin's Scherzo No. 3.

Note: This only measures 2D wrist movement in pixels and digital signal amplitude in dBFS—not muscle tension, injury risk, calibrated SPL, or musical quality.

## Results (10 matched pairs, df = 9)
- Mean wrist speed: A = 886.622 px/s, B = 668.656 px/s (diff = +217.966 px/s, 95% CI [+191.497, +244.435], t(9) = 18.628, p = 1.70e-08, d_z = 5.891)
- Wrist path length: A = 4132.916 px, B = 3051.699 px (diff = +1081.217 px, 95% CI [+946.538, +1215.897], t(9) = 18.161, p = 2.12e-08, d_z = 5.743)
- Mean RMS amplitude: A = -28.459 dBFS, B = -28.894 dBFS (diff = +0.435 dB, 95% CI [+0.100, +0.770], t(9) = 2.934, p = 0.0167, d_z = 0.928)

All 21 attacks per trial were averaged into one trial mean before pairing to avoid pseudoreplication. Tracking coverage was ~99.6% in both conditions.

## Files
- `src/` - Python scripts for kinematics, RMS stats, figures, and onset checks.
- `data/processed/` - Wrist coordinate CSVs, playing intervals, verified onsets (`chopin_final_onsets.csv`), and summary tables.
- `outputs/` - Final figures (`figure1_wrist_speed_paired.png`, `figure2_rms_differences.png`), the four manually verified onset diagnostic plots (`A08`, `B05`, `B07`, `B09`), and early test/check plots.
- `samples/` - Sample MediaPipe-tracked videos and matching `.wav` audio files:
  - `chopin_A01_tracked.mp4`, `chopin_A01.wav`, `chopin_B01_tracked.mp4`, & `chopin_B01.wav`: Representative matched pair comparing Condition A (natural wrist) vs. Condition B (stiffened wrist).
  - `chopin_A08_tracked.mp4`, `chopin_A08.wav`, `chopin_B08_tracked.mp4`, & `chopin_B08.wav`: The only pair where Condition B had higher RMS amplitude (-0.426 dB); A08 also contains one of the four manually verified borderline attacks.

## Raw Data
Raw `.mp4` recordings with audio and the remaining tracked videos and `.wav` audio files are left out of GitHub because of file size limits and are stored locally.

## AI Disclosure
I designed the experiment, collected the raw data, chose the primary kinematic and acoustic metrics, performed the manual onset verification, and wrote the final interpretations. I used Google Gemini and ChatGPT to help write and debug the Python scripts for data processing, statistical analysis, and figure generation, as well as to assist with the statistical formulas and the editing and formatting of this paper.