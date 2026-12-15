
import cv2
import numpy as np


class CameraEngine:
    """
    Centralized webcam manager for KAGE.

    Responsible for opening, configuring, reading
    and releasing the camera.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        mirror: bool = True,
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.mirror = mirror

        self.capture = None
        self.is_opened = False

    def open(self):
        if self.is_opened:
            return

        self.capture = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        if not self.capture.isOpened():
            self.capture.release()
            self.capture = None
            raise RuntimeError(
                f"Could not open camera {self.camera_index}"
            )

        self.capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self.capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

        self.capture.set(
            cv2.CAP_PROP_FPS,
            self.target_fps
        )

        self.is_opened = True

    def read(self) -> np.ndarray | None:
        if not self.is_opened or self.capture is None:
            raise RuntimeError(
                "Camera is not opened. Call open() first."
            )

        success, frame = self.capture.read()

        if not success or frame is None:
            return None

        if self.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def get_properties(self) -> dict:
        if not self.is_opened or self.capture is None:
            return {}

        return {
            "width": int(
                self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            ),
            "height": int(
                self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            ),
            "fps": self.capture.get(cv2.CAP_PROP_FPS),
        }

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.is_opened = False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
