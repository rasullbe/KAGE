
import time
from pathlib import Path

import cv2
import numpy as np

from kage.segmentation.person_segmenter import PersonSegmenter


WINDOW_NAME = "KAGE - Optimized Segmentation"

SEGMENTATION_WIDTH = 256


def main():
    root = Path(__file__).resolve().parents[3]

    model_path = (
        root
        / "models"
        / "segmentation"
        / "selfie_segmenter_landscape.tflite"
    )

    segmenter = PersonSegmenter(str(model_path))

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not camera.isOpened():
        segmenter.close()
        raise RuntimeError("Could not open webcam")

    fps = 0.0
    previous_time = time.perf_counter()

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            original_height, original_width = frame.shape[:2]

            # Reduce the frame while preserving its aspect ratio.
            scale = SEGMENTATION_WIDTH / original_width

            small_width = SEGMENTATION_WIDTH
            small_height = max(1, int(original_height * scale))

            small_frame = cv2.resize(
                frame,
                (small_width, small_height),
                interpolation=cv2.INTER_AREA
            )

            # Run segmentation on the smaller frame.
            small_mask = segmenter.process(small_frame)

            # Smooth the mask before enlarging it.
            small_mask = cv2.GaussianBlur(
                small_mask.astype(np.float32),
                (0, 0),
                sigmaX=1.0
            )

            # Resize the mask to the original camera resolution.
            mask = cv2.resize(
                small_mask,
                (original_width, original_height),
                interpolation=cv2.INTER_LINEAR
            )

            alpha = np.clip(
                (mask - 0.15) / 0.7,
                0.0,
                1.0
            )

            alpha = alpha[:, :, None]

            foreground = frame.astype(np.float32)
            background = np.zeros_like(foreground)

            result = (
                foreground * alpha
                + background * (1.0 - alpha)
            )

            result = np.clip(result, 0, 255).astype(np.uint8)

            # Calculate smoothed FPS.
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

            cv2.putText(
                result,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (80, 220, 100),
                2
            )

            cv2.imshow(WINDOW_NAME, result)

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
        segmenter.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
