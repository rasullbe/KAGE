
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from kage.core.vision_engine import VisionEngine


WINDOW_NAME = "KAGE - Vision Engine"


def draw_hand_landmarks(frame, hands):
    connections = (
        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
    )

    height, width = frame.shape[:2]

    for hand in hands:
        landmarks = hand["landmarks"]
        points = []

        for landmark in landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x, y))

        for connection in connections:
            cv2.line(
                frame,
                points[connection.start],
                points[connection.end],
                (80, 220, 100),
                2
            )

        for point in points:
            cv2.circle(frame, point, 4, (255, 180, 50), -1)

        label = (
            f"Hand {hand['index'] + 1}: "
            f"{hand['gesture']} "
            f"({hand['confidence']:.0%})"
        )

        cv2.putText(
            frame,
            label,
            (15, 35 + hand["index"] * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if hand["stable"] else (0, 200, 255),
            2
        )

    return frame


def create_mask_view(mask, width, height):
    mask = np.clip(mask, 0.0, 1.0)

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    mask = (mask * 255).astype(np.uint8)

    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def main():
    root = Path(__file__).resolve().parents[3]

    engine = VisionEngine(root)

    frame_count = 0
    fps = 0.0
    previous_time = time.perf_counter()

    try:
        engine.start()

        print("KAGE Vision Engine started")
        print("Press Q or ESC to exit")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            result = engine.process_frame()

            if result is None:
                print("Failed to process camera frame")
                break

            frame = result["frame"].copy()

            frame = draw_hand_landmarks(
                frame,
                result["hands"]
            )

            height, width = frame.shape[:2]

            mask_view = create_mask_view(
                result["person_mask"],
                width,
                height
            )

            # Display events in the terminal.
            for hand in result["hands"]:
                event = hand["event"]

                if event is not None:
                    print(
                        f"[KAGE EVENT] {event.event_name} "
                        f"| Hand: {event.hand_index + 1}"
                    )

            # Calculate display FPS.
            current_time = time.perf_counter()
            delta = current_time - previous_time
            previous_time = current_time

            if delta > 0:
                current_fps = 1.0 / delta

                fps = (
                    current_fps
                    if fps == 0
                    else fps * 0.9 + current_fps * 0.1
                )

            processing_ms = result["processing_time"] * 1000

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, height - 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 220, 100),
                2
            )

            cv2.putText(
                frame,
                f"Processing: {processing_ms:.1f} ms",
                (15, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (80, 220, 100),
                2
            )

            cv2.putText(
                mask_view,
                "PERSON MASK",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            combined = np.hstack((frame, mask_view))

            cv2.imshow(WINDOW_NAME, combined)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        engine.stop()
        cv2.destroyAllWindows()
        print("KAGE Vision Engine stopped")


if __name__ == "__main__":
    main()
