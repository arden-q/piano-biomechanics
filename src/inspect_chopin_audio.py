
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent.parent

AUDIO_FILE = (
    PROJECT_DIR / "data" / "processed" / "audio" / "chopin_A01.wav"
)

INTERVALS_FILE = (
    PROJECT_DIR / "data" / "processed" / "playing_intervals.csv"
)

OUTPUT_DIR = PROJECT_DIR / "outputs" / "graphs"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load stereo audio
    audio, sr = sf.read(AUDIO_FILE, dtype="float32", always_2d=True)

    # Combine channels for onset visualization only.
    # Original stereo audio remains unchanged.
    mono = np.mean(audio, axis=1)

    duration = len(mono) / sr
    times = np.arange(len(mono)) / sr

    # Calculate RMS envelope
    frame_length = 2048
    hop_length = 256

    rms = librosa.feature.rms(
        y=mono,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    rms_times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=sr,
        hop_length=hop_length
    )

    # Calculate onset strength without automatically deciding
    # which peaks are actual note attacks.
    onset_strength = librosa.onset.onset_strength(
        y=mono,
        sr=sr,
        hop_length=hop_length
    )

    onset_times = librosa.frames_to_time(
        np.arange(len(onset_strength)),
        sr=sr,
        hop_length=hop_length
    )

    # Retrieve manually marked playing interval
    intervals = pd.read_csv(INTERVALS_FILE)
    interval = intervals[intervals["trial"] == "A01"].iloc[0]

    start = float(interval["start_time_s"])
    end = float(interval["end_time_s"])

    # Create diagnostic figure
    fig, axes = plt.subplots(
        3, 1,
        figsize=(15, 10),
        sharex=True
    )

    # Waveform
    axes[0].plot(times, mono, linewidth=0.35)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Chopin A01 — Audio Diagnostic")

    # RMS
    axes[1].plot(rms_times, rms, linewidth=0.8)
    axes[1].set_ylabel("RMS amplitude")

    # Onset strength
    axes[2].plot(onset_times, onset_strength, linewidth=0.8)
    axes[2].set_ylabel("Onset strength")
    axes[2].set_xlabel("Time (seconds)")

    for ax in axes:
        ax.axvline(start, linestyle="--", color="green",
                   label="Playing interval start")
        ax.axvline(end, linestyle="--", color="red",
                   label="Playing interval end")
        ax.grid(True, alpha=0.25)

    axes[0].legend()
    plt.tight_layout()

    output_path = OUTPUT_DIR / "chopin_A01_audio_diagnostic.png"
    plt.savefig(output_path, dpi=180)
    plt.show()

    print(f"Sample rate: {sr}")
    print(f"Channels: {audio.shape[1]}")
    print(f"Duration: {duration:.3f} seconds")
    print(f"Playing interval: {start:.3f}–{end:.3f} seconds")
    print(f"Saved graph: {output_path}")


if __name__ == "__main__":
    main()
