
from pathlib import Path
import cv2
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VIDEO_DIR = PROJECT_ROOT / "outputs" / "videos"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "playing_intervals.csv"

TRIALS = [
    "A01", "B01", "B02", "A02", "A03",
    "B03", "B04", "A04", "A05", "B05",
    "B06", "A06", "A07", "B07", "B08",
    "A08", "A09", "B09", "B10", "A10",
]


def mark_video(trial):

    video_path = VIDEO_DIR / f"chopin_{trial}_tracked.mp4"

    if not video_path.exists():
        print(f"Missing video: {video_path}")
        return None

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_number = 0
    start_frame = None
    end_frame = None
    playing = False

    print(f"\n--- {trial} ---")
    print("SPACE = play/pause")
    print("LEFT / RIGHT = previous / next frame")
    print("A / D = jump backward / forward 5 seconds")
    print("S = mark first octave attack")
    print("E = mark final octave attack")
    print("ENTER = save and continue")
    print("R = reset markers")
    print("Q = quit")

    while True:

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()

        if not ret:
            playing = False
            frame_number = min(frame_number, total_frames - 1)
            break

        timestamp = frame_number / fps

        status = "PLAYING" if playing else "PAUSED"

        cv2.putText(
            frame,
            f"{trial} | Frame {frame_number}/{total_frames} | "
            f"{timestamp:.3f}s | {status}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        start_text = (
            f"START: {start_frame}"
            if start_frame is not None else "START: not marked"
        )

        end_text = (
            f"END: {end_frame}"
            if end_frame is not None else "END: not marked"
        )

        cv2.putText(
            frame, start_text, (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 255, 0), 2
        )

        cv2.putText(
            frame, end_text, (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 165, 255), 2
        )

        cv2.imshow("Mark Playing Intervals", frame)

        wait_time = max(1, int(1000 / fps)) if playing else 0
        key = cv2.waitKey(wait_time) & 0xFF

        if key == 255:
            if playing:
                frame_number = min(frame_number + 1, total_frames - 1)
                if frame_number == total_frames - 1:
                    playing = False
            continue

        if key == ord(" "):
            playing = not playing

        elif key == 83 or key == 3:
            playing = False
            frame_number = min(frame_number + 1, total_frames - 1)

        elif key == 81 or key == 2:
            playing = False
            frame_number = max(frame_number - 1, 0)

        elif key == ord("a"):
            playing = False
            frame_number = max(
                0, frame_number - round(5 * fps)
            )

        elif key == ord("d"):
            playing = False
            frame_number = min(
                total_frames - 1,
                frame_number + round(5 * fps)
            )

        elif key == ord("s"):
            start_frame = frame_number
            print(f"{trial} start: frame {start_frame}, {timestamp:.3f}s")

        elif key == ord("e"):
            end_frame = frame_number
            print(f"{trial} end: frame {end_frame}, {timestamp:.3f}s")

        elif key in (10, 13):
            if start_frame is not None and end_frame is not None:
                if end_frame <= start_frame:
                    print("End must be after start.")
                else:
                    break
            else:
                print("Mark both start and end first.")

        elif key == ord("r"):
            start_frame = None
            end_frame = None
            print("Markers reset.")

        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return "QUIT"

        if playing:
            frame_number = min(frame_number + 1, total_frames - 1)

    cap.release()
    cv2.destroyAllWindows()

    return {
        "trial": trial,
        "condition": trial[0],
        "start_frame": start_frame,
        "end_frame": end_frame,
        "start_time_s": start_frame / fps,
        "end_time_s": end_frame / fps,
        "fps": fps,
    }


def main():

    results = []

    for trial in TRIALS:

        result = mark_video(trial)

        if result == "QUIT":
            break

        if result is not None:
            results.append(result)

            with open(OUTPUT_FILE, "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=results[0].keys()
                )
                writer.writeheader()
                writer.writerows(results)

            print(f"Saved {len(results)}/{len(TRIALS)} intervals.")

    print("\nInterval marking finished.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
