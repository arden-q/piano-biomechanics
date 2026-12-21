
from pathlib import Path
import subprocess
import csv
import soundfile as sf
import imageio_ffmpeg


PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "audio"

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    video_files = sorted(RAW_DIR.glob("chopin_*.mp4"))

    if len(video_files) != 20:
        raise RuntimeError(
            f"Expected 20 Chopin recordings, found {len(video_files)}."
        )

    report = []

    print("EXTRACTING CHOPIN AUDIO")
    print("=" * 45)

    for video_path in video_files:
        output_path = OUTPUT_DIR / f"{video_path.stem}.wav"

        command = [
            FFMPEG,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", str(video_path),
            "-map", "0:a:0",
            "-vn",
            "-c:a", "pcm_s24le",
            str(output_path),
        ]

        try:
            subprocess.run(command, check=True)

            audio, sample_rate = sf.read(
                output_path,
                dtype="float32",
                always_2d=True
            )

            duration = len(audio) / sample_rate

            report.append({
                "trial": video_path.stem,
                "sample_rate": sample_rate,
                "channels": audio.shape[1],
                "duration_s": duration,
                "samples": len(audio),
                "status": "success"
            })

            print(
                f"{video_path.stem}: "
                f"{sample_rate} Hz, "
                f"{audio.shape[1]} channels, "
                f"{duration:.2f} seconds"
            )

        except Exception as error:
            report.append({
                "trial": video_path.stem,
                "sample_rate": "",
                "channels": "",
                "duration_s": "",
                "samples": "",
                "status": f"FAILED: {error}"
            })

            print(f"FAILED: {video_path.name}: {error}")

    report_path = OUTPUT_DIR / "extraction_report.csv"

    with open(report_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)

    successes = sum(
        row["status"] == "success" for row in report
    )

    print("=" * 45)
    print(f"Successfully extracted: {successes}/20")
    print(f"Audio folder: {OUTPUT_DIR}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
