
import time
from pathlib import Path

import cv2
import numpy as np

from kage.core.vision_engine import VisionEngine
from kage.effects.background_manager import BackgroundManager


WINDOW_NAME = "KAGE - Background Diagnostics"


def make_preview(image, width=640, height=360):
    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def main():
    root = Path(__file__).resolve().parents[3]

    engine = VisionEngine(root)
    manager = BackgroundManager(
        mask_threshold=0.10,
        capture_delay=3.0,
        capture_frames=12,
        max_person_ratio=0.025,
        learning_rate=0.08,
    )

    output_dir = root / "debug"
    output_dir.mkdir(exist_ok=True)

    status = "Press B, leave the frame, wait for capture"
    previous_time = time.perf_counter()

    try:
        engine.start()

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL,
        )

        print("\nKAGE BACKGROUND DIAGNOSTICS")
        print("B - Capture clean background")
        print("S - Save diagnostic images")
        print("Q - Quit\n")

        while True:
            data = engine.process_frame()

            if data is None:
                continue

            frame = data["frame"]
            raw_mask = data["person_mask"]

            current_time = time.perf_counter()
            previous_time = current_time

            manager_status = manager.update(
                frame,
                raw_mask,
                current_time=current_time,
                allow_learning=True,
            )

            height, width = frame.shape[:2]

            mask = cv2.resize(
                raw_mask.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )

            mask = np.clip(
                np.nan_to_num(mask),
                0.0,
                1.0,
            )

            # White means detected person.
            mask_preview = (
                mask * 255
            ).astype(np.uint8)

            background = manager.get_background()

            if background is None:
                background = np.zeros_like(frame)

                composite = frame.copy()
                composite_status = "BACKGROUND NOT AVAILABLE"
            else:
                # Direct replacement test.
                person_region = mask > 0.22

                composite = frame.copy()
                composite[person_region] = background[person_region]

                composite_status = "BACKGROUND AVAILABLE"

            coverage = manager.get_coverage()
            person_ratio = float(np.mean(mask > 0.22)) * 100.0

            camera_view = make_preview(frame)
            mask_view = make_preview(mask_preview)
            background_view = make_preview(background)
            composite_view = make_preview(composite)

            cv2.putText(
                camera_view,
                "CAMERA",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                mask_view,
                "PERSON MASK",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                background_view,
                "CLEAN BACKGROUND",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                composite_view,
                "COMPOSITE",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            if mask_view.ndim == 2:
                mask_view = cv2.cvtColor(mask_view, cv2.COLOR_GRAY2BGR)

            top = np.hstack((
                camera_view,
                mask_view,
            ))

            bottom = np.hstack((
                background_view,
                composite_view,
            ))

            dashboard = np.vstack((
                top,
                bottom,
            ))
            cv2.putText(
                dashboard,
                f"Background coverage: {coverage:.1f}%",
                (15, 755),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                dashboard,
                f"Detected person area: {person_ratio:.1f}%",
                (15, 785),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                dashboard,
                status,
                (15, 825),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
            )

            cv2.imshow(
                WINDOW_NAME,
                dashboard,
            )

            key = cv2.waitKeyEx(1)

            if key != -1:
                key &= 0xFF

            if key in (ord("b"), ord("B")):
                manager.request_capture()
                status = "Leave the frame!"

            elif key in (ord("s"), ord("S")):
                if background is not None:
                    cv2.imwrite(
                        str(output_dir / "camera.png"),
                        frame,
                    )

                    cv2.imwrite(
                        str(output_dir / "mask.png"),
                        mask_preview,
                    )

                    cv2.imwrite(
                        str(output_dir / "background.png"),
                        background,
                    )

                    cv2.imwrite(
                        str(output_dir / "composite.png"),
                        composite,
                    )

                    status = (
                        f"Images saved to {output_dir}"
                    )

                    print(status)

            elif key in (ord("q"), ord("Q"), 27):
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE,
            ) < 1:
                break

    finally:
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


