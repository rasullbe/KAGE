
import time
from pathlib import Path

import cv2
import mediapipe as mp

from kage.gestures.gesture_recognizer import GestureRecognizer
from kage.gestures.gesture_stabilizer import GestureStabilizer
from kage.core.gesture_controller import GestureController


WINDOW_NAME = "KAGE - Gesture Recognition"


class HandTracker:
    def __init__(self, model_path: str, max_hands: int = 2):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )

        self.landmarker = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )
        self.previous_timestamp = -1

    def process(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            self.previous_timestamp + 1
        )

        self.previous_timestamp = timestamp

        return self.landmarker.detect_for_video(mp_image, timestamp)

    def close(self):
        self.landmarker.close()


def draw_landmarks(frame, result):
    connections = (
        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
    )

    height, width = frame.shape[:2]

    for hand_landmarks in result.hand_landmarks:
        points = []

        for landmark in hand_landmarks:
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

    return frame


def main():
    root = Path(__file__).resolve().parents[3]
    model_path = root / "models" / "hand_landmarker.task"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    tracker = HandTracker(str(model_path))
    recognizer = GestureRecognizer()
    controller = GestureController(cooldown=0.5)

    stabilizers = [
        GestureStabilizer(required_frames=6)
        for _ in range(2)
    ]

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        tracker.close()
        raise RuntimeError("Could not open webcam")

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            result = tracker.process(frame)
            frame = draw_landmarks(frame, result)

            hand_count = len(result.hand_landmarks)

            cv2.putText(
                frame,
                f"Hands: {hand_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (80, 220, 100),
                2
            )

            for index, landmarks in enumerate(result.hand_landmarks):
                gesture = recognizer.recognize(landmarks)

                stabilized = stabilizers[index].update(
                    gesture.name,
                    gesture.confidence
                )

                event = controller.update(
                    gesture_name=stabilized.name,
                    stable=stabilized.stable,
                    hand_index=index
                )

                if event is not None:
                    print(
                        f"[KAGE EVENT] {event.event_name} "
                        f"| Hand: {event.hand_index + 1}"
                    )

                label = (
                    f"Hand {index + 1}: "
                    f"{stabilized.name} "
                    f"({stabilized.confidence:.0%})"
                )

                color = (
                    (0, 255, 0)
                    if stabilized.stable
                    else (0, 200, 255)
                )

                cv2.putText(
                    frame,
                    label,
                    (20, 80 + index * 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

            for index in range(hand_count, len(stabilizers)):
                stabilizers[index].reset()
                controller.reset_hand(index)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        camera.release()
        tracker.close()
        controller.reset()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
