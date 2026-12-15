
import cv2

from kage.camera.camera_engine import CameraEngine


def main():
    camera = CameraEngine(
        camera_index=0,
        width=1280,
        height=720,
        target_fps=30,
        mirror=True
    )

    try:
        camera.open()

        print("Camera started")
        print("Properties:", camera.get_properties())

        cv2.namedWindow(
            "KAGE - Camera Engine",
            cv2.WINDOW_NORMAL
        )

        while True:
            frame = camera.read()

            if frame is None:
                print("Failed to read camera frame")
                break

            cv2.imshow("KAGE - Camera Engine", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            if cv2.getWindowProperty(
                "KAGE - Camera Engine",
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        camera.close()
        cv2.destroyAllWindows()
        print("Camera stopped")


if __name__ == "__main__":
    main()
