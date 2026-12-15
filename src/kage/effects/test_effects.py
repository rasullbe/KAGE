
import time
from pathlib import Path

import cv2

from kage.core.vision_engine import VisionEngine
from kage.effects.effect_manager import EffectManager
from kage.effects.shadow_dissolve import ShadowDissolveEffect


WINDOW_NAME = "KAGE - Shadow Dissolve"


def main():
    root = Path(__file__).resolve().parents[3]

    vision = VisionEngine(root)

    effects = EffectManager()
    effects.register(ShadowDissolveEffect())

    previous_time = time.perf_counter()
    fps = 0.0

    try:
        vision.start()

        print("KAGE Visual Effects Engine started")
        print("E - activate Shadow Dissolve")
        print("Q / ESC - exit")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            current_time = time.perf_counter()
            delta_time = current_time - previous_time
            previous_time = current_time

            result = vision.process_frame()

            if result is None:
                break

            frame = result["frame"]

            output = effects.update(
                frame,
                result["person_mask"],
                delta_time
            )

            if delta_time > 0:
                current_fps = 1.0 / delta_time
                fps = (
                    current_fps
                    if fps == 0
                    else fps * 0.9 + current_fps * 0.1
                )

            active_name = (
                effects.active_effect.name
                if effects.active_effect is not None
                and effects.active_effect.is_active
                else "None"
            )

            cv2.putText(
                output,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 220, 100),
                2
            )

            cv2.putText(
                output,
                f"Effect: {active_name}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 220, 100),
                2
            )

            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("e"):
                effects.activate("Shadow Dissolve")
                print("[KAGE] Shadow Dissolve activated")

            elif key == ord("q") or key == 27:
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        effects.deactivate()
        vision.stop()
        cv2.destroyAllWindows()

        print("KAGE Visual Effects Engine stopped")


if __name__ == "__main__":
    main()
