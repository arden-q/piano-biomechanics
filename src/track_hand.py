
from pathlib import Path
import csv

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
VIDEO_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "videos"
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


# Recording order
INPUT_FILES = [
    "chopin_A01.mp4",
    "chopin_B01.mp4",
    "chopin_B02.mp4",
    "chopin_A02.mp4",
    "chopin_A03.mp4",
    "chopin_B03.mp4",
    "chopin_B04.mp4",
    "chopin_A04.mp4",
    "chopin_A05.mp4",
    "chopin_B05.mp4",
    "chopin_B06.mp4",
    "chopin_A06.mp4",
    "chopin_A07.mp4",
    "chopin_B07.mp4",
    "chopin_B08.mp4",
    "chopin_A08.mp4",
    "chopin_A09.mp4",
    "chopin_B09.mp4",
    "chopin_B10.mp4",
    "chopin_A10.mp4",
]


# Tracking settings
NUM_HANDS = 2
ROI = (500, 50, 1250, 650)
TARGET_HANDEDNESS = "Right"
WRIST_INDEX = 0


def get_handedness(result, hand_index):
    try:
        return result.handedness[hand_index][0].category_name
    except (IndexError, AttributeError):
        return "Unknown"


def wrist_inside_roi(hand_landmarks, width, height):
    wrist = hand_landmarks[WRIST_INDEX]

    x = int(wrist.x * width)
    y = int(wrist.y * height)

    x_min, y_min, x_max, y_max = ROI

    return x_min <= x <= x_max and y_min <= y <= y_max


def draw_tracking(frame, wrist, width, height, frame_number):
    x = int(wrist.x * width)
    y = int(wrist.y * height)

    x_min, y_min, x_max, y_max = ROI

    cv2.rectangle(
        frame,
        (x_min, y_min),
        (x_max, y_max),
        (255, 255, 0),
        2,
    )

    cv2.circle(frame, (x, y), 7, (0, 255, 0), -1)

    cv2.putText(
        frame,
        f"Frame: {frame_number}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )


def save_coordinates(rows, output_path):
    columns = [
        "frame",
        "timestamp_s",
        "hand_index",
        "handedness",
        "landmark",
        "x",
        "y",
        "z",
        "pixel_x",
        "pixel_y",
    ]

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def process_video(video_name, landmarker):
    input_path = INPUT_DIR / video_name

    if not input_path.exists():
        print(f"Missing video: {input_path}")
        return

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        print(f"Could not open: {video_name}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\nProcessing {video_name}: {width}x{height}, {fps:.3f} FPS")

    video_stem = Path(video_name).stem

    csv_path = OUTPUT_DIR / f"{video_stem}_coordinates.csv"
    video_path = VIDEO_OUTPUT_DIR / f"{video_stem}_tracked.mp4"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        print(f"Could not create output video: {video_path}")
        cap.release()
        return

    rows = []
    frame_number = 0
    frames_with_target = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        timestamp_s = frame_number / fps
        timestamp_ms = int(timestamp_s * 1000)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        x_min, y_min, x_max, y_max = ROI

        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            (255, 255, 0),
            2,
        )

        if result.hand_landmarks:
            for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
                handedness = get_handedness(result, hand_index)

                if handedness != TARGET_HANDEDNESS:
                    continue

                if not wrist_inside_roi(hand_landmarks, width, height):
                    continue

                frames_with_target += 1

                wrist = hand_landmarks[WRIST_INDEX]

                draw_tracking(
                    frame,
                    wrist,
                    width,
                    height,
                    frame_number,
                )

                pixel_x = wrist.x * width
                pixel_y = wrist.y * height

                rows.append({
                    "frame": frame_number,
                    "timestamp_s": timestamp_s,
                    "hand_index": hand_index,
                    "handedness": handedness,
                    "landmark": "WRIST",
                    "x": wrist.x,
                    "y": wrist.y,
                    "z": wrist.z,
                    "pixel_x": pixel_x,
                    "pixel_y": pixel_y,
                })

        writer.write(frame)
        frame_number += 1

    cap.release()
    writer.release()

    save_coordinates(rows, csv_path)

    print(f"Frames processed: {frame_number}")
    print(f"Frames with target wrist: {frames_with_target}")
    print(f"Tracking coverage: {frames_with_target / frame_number:.2%}")
    print(f"Coordinate CSV: {csv_path}")
    print(f"Tracked video: {video_path}")


def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for video_name in INPUT_FILES:
            process_video(video_name, landmarker)

    print("\nAll requested videos processed.")


if __name__ == "__main__":
    main()
