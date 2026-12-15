
import time
from pathlib import Path

import cv2

from kage.core.vision_engine import VisionEngine
from kage.effects.background_manager import BackgroundManager
from kage.effects.shadow_dissolve import InfinityDisintegrationEffect


WINDOW_NAME = "KAGE - Infinity Disintegration"


def main():
    root = Path(__file__).resolve().parents[3]

    engine = VisionEngine(root)

    effect = InfinityDisintegrationEffect(
        duration=3.5,
        particle_rate=1200,
        max_particles=18000,
        wave_noise=0.07,
        wind=30.0,
    )

    background_manager = BackgroundManager(
        mask_threshold=0.10,
        capture_delay=3.0,
        capture_frames=8,
        max_person_ratio=0.025,
        learning_rate=0.08,
    )

    previous_time = time.perf_counter()
    status = "Move around to teach KAGE the background"

    try:
        engine.start()

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL,
        )

        print("\nKAGE Infinity Disintegration")
        print("B - Capture clean background (3-second countdown)")
        print("E - Start effect")
        print("R - Reset effect")
        print("C - Cancel background capture")
        print("Q - Quit\n")

        while True:
            vision_result = engine.process_frame()

            if vision_result is None:
                continue

            frame = vision_result["frame"]
            person_mask = vision_result["person_mask"]

            current_time = time.perf_counter()

            delta_time = current_time - previous_time
            previous_time = current_time

            # Learn the background automatically.
            # Freeze learning while the effect is running.
            manager_status = background_manager.update(
                frame,
                person_mask,
                current_time=current_time,
                allow_learning=not effect.is_active,
            )

            output = frame.copy()

            if effect.is_active:
                clean_background = background_manager.get_background()

                if clean_background is not None:
                    effect.set_background(clean_background)

                    output = effect.update(
                        frame,
                        person_mask,
                        delta_time,
                    )
                else:
                    status = "Not enough background data!"

            coverage = background_manager.get_coverage()

            # Display status.
            if background_manager.capture_requested_at is not None:
                status = manager_status

            color = (80, 220, 100)

            if coverage < 95:
                color = (0, 190, 255)

            if effect.is_active:
                status = f"INFINITY DISINTEGRATION | {effect.progress * 100:.0f}%"
                color = (180, 100, 255)

            cv2.rectangle(
                output,
                (0, 0),
                (output.shape[1], 105),
                (20, 20, 20),
                -1,
            )

            cv2.putText(
                output,
                status,
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
            )

            cv2.putText(
                output,
                f"Background coverage: {coverage:.1f}%",
                (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            cv2.putText(
                output,
                "B: Capture | E: Effect | R: Reset | C: Cancel | Q: Quit",
                (15, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                WINDOW_NAME,
                output,
            )

            key = cv2.waitKeyEx(1)

            if key != -1:
                key &= 0xFF

            if key in (ord("b"), ord("B")):
                if effect.is_active:
                    status = "Reset effect before capturing background"
                else:
                    background_manager.request_capture()
                    status = "Leave the frame!"

            elif key in (ord("e"), ord("E")):
                if effect.is_active:
                    status = "Effect already running"
                else:
                    clean_background = background_manager.get_background()

                    if clean_background is None:
                        status = "Background is not ready!"
                    else:
                        effect.set_background(clean_background)
                        effect.start()
                        status = "INFINITY DISINTEGRATION!"

            elif key in (ord("r"), ord("R")):
                effect.stop()
                status = "Effect reset"

            elif key in (ord("c"), ord("C")):
                background_manager.cancel_capture()
                status = "Background capture cancelled"

            elif key in (ord("q"), ord("Q"), 27):
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE,
            ) < 1:
                break

    finally:
        effect.stop()
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
